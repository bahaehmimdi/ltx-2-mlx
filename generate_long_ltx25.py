"""Very long LTX-2.3 videos (distilled (LTX-2.5), bf16, single Mac): chunk after chunk, the tail is carried as
LATENTS (never decoded and re-encoded), the whole clip is decoded once at the end. Each chunk is saved in
--work-dir, so an interrupted run resumes where it stopped."""
import argparse, os, sys, time
from pathlib import Path
os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")
import mlx.core as mx
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src")); sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))
MODEL_DIR = Path(os.environ["LTX25_MODEL_DIR"]) if os.environ.get("LTX25_MODEL_DIR") else sorted((Path.home() / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]
ap = argparse.ArgumentParser()
ap.add_argument("--prompt-file", action="append", required=True, help="one per chunk, the last one repeats")
ap.add_argument("--seconds", type=float, required=True); ap.add_argument("--chunk-frames", type=int, default=240)
ap.add_argument("--height", type=int, default=704); ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--video", help="source tail to continue (8k+1 frames, size on the 64 grid); --seconds counts the NEW video")
ap.add_argument("--anchor", help="video whose FIRST frame latent is shown to every chunk (identity reference)")
ap.add_argument("--end-anchor", help="video whose FIRST frame is shown as a keyframe at the END of every chunk (keeps framing/identity from drifting)")
ap.add_argument("--end-strength", type=float, default=0.8)
ap.add_argument("--anchor-frame-idx", type=int, default=-8, help="pixel position of the reference, relative to the chunk start")
ap.add_argument("--carry", type=int, default=4, help="latent frames handed to the next chunk (1 = only the last latent)")
ap.add_argument("--lora", action="append", default=[], help="extra LoRA fused into both stages (repeatable)"); ap.add_argument("--lora-strength", type=float, default=1.0)
ap.add_argument("--ingredient", action="append", default=[], help="separate view of the character (image), repeatable")
ap.add_argument("--ingredient-mode", default="guide", choices=["guide", "reference", "msr"],
                help="guide: keyframe guide before the chunk; reference: IC-LoRA reference tokens (needs the Ingredients --lora)")
ap.add_argument("--no-decode", action="store_true", help="stop once every chunk latent is saved in --work-dir (decode later from disk, e.g. decode_chunks_diff.py)")
ap.add_argument("--msr-slot", default=os.path.expanduser("~/models/licon_msr/msr_v2_slot.safetensors"), help="Licon MSR slot-embedding tensors (--ingredient-mode msr)")
ap.add_argument("--msr-frames", type=int, default=25, help="reference image repeated into a still clip of this many frames (25 or 33)")
ap.add_argument("--stage1-steps", type=int, default=None, help="stage 1 denoising steps (default: full distilled table = 8)"); ap.add_argument("--stage2-steps", type=int, default=None, help="stage 2 steps (default 3; fewer = faster, keeps the tail of the schedule)")
ap.add_argument("--phase", type=int, default=0, choices=[0, 1, 2], help="0 = stage 1+2 per chunk; 1 = stage 1 only, tokens stored in s1_NNN.safetensors (to check before spending time on stage 2); 2 = stage 2 from those files")
ap.add_argument("--s1-dir", default=None, help="phase 2: directory holding the s1_NNN.safetensors written by --phase 1 (the phase-1 work dir)")
ap.add_argument("--fps", type=float, default=24.0); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--work-dir", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
FPS = a.fps
if a.chunk_frames % 8:
    raise SystemExit("--chunk-frames must be a multiple of 8")
work = Path(a.work_dir).expanduser(); work.mkdir(parents=True, exist_ok=True)
prompts = [Path(p).expanduser().read_text().strip() for p in a.prompt_file]
from ltx_core_mlx.utils.positions import compute_audio_token_count
from ltx_pipelines_mlx.extend_distilled import (ExtendDistilledPipeline, _Carry, _pin_prefix, carry_audio_tokens,
                                                carry_latent_frames, fit_audio_latent)
from ltx25_common import pre_encode
from ltx_core_mlx.conditioning.types.keyframe_cond import VideoConditionByKeyframeIndex
from ltx_core_mlx.conditioning.types.reference_video_cond import VideoConditionByReferenceLatent
from ltx_core_mlx.utils.positions import compute_video_positions
_SLOT = None
def msr_slot_embedding(slot_id):
    """Licon MSR slot embedding (fourier_mlp): scalar slot_id/16 -> [x, sin(f*x), cos(f*x)] -> SiLU MLP -> 128 channels."""
    global _SLOT
    if _SLOT is None: _SLOT = {k: v.astype(mx.float32) for k, v in mx.load(a.msr_slot).items()}
    x = mx.array(float(slot_id) / 16.0); ph = x * _SLOT["reference_slot_embedding.frequencies"]
    feat = mx.concatenate([x.reshape(1), mx.sin(ph), mx.cos(ph)])
    h = feat @ _SLOT["reference_slot_embedding.net.0.weight"].T + _SLOT["reference_slot_embedding.net.0.bias"]
    h = h * mx.sigmoid(h)
    return h @ _SLOT["reference_slot_embedding.net.2.weight"].T + _SLOT["reference_slot_embedding.net.2.bias"]
def msr_items(tokens, dims):
    n = len(tokens); out = []
    for s_, t in enumerate(tokens, 1):
        fr = t.shape[1] // (dims[1] * dims[2])  # latent frames of this reference
        pos = compute_video_positions(fr, dims[1], dims[2], frame_rate=a.fps)
        idx = mx.repeat(mx.arange(fr).astype(mx.float32), dims[1] * dims[2])  # temporal scale 1 (MSR), all before the target start
        pos = mx.concatenate([((idx - fr - (n - s_)) / a.fps)[None, :, None], pos[:, :, 1:]], axis=2)
        out.append(VideoConditionByReferenceLatent(reference_latent=t, reference_positions=pos, downscale_factor=1, strength=1.0))
    return out
def ingredient_items(tokens, dims):
    if a.ingredient_mode == "msr":
        return msr_items(tokens, dims)
    if a.ingredient_mode == "guide":  # each view at its own time, before the chunk
        return [VideoConditionByKeyframeIndex(-8 * (k + 1), t, dims, a.fps) for k, t in enumerate(tokens)]
    pos = compute_video_positions(1, dims[1], dims[2], frame_rate=a.fps)
    return [VideoConditionByReferenceLatent(reference_latent=t, reference_positions=pos, downscale_factor=1, strength=1.0) for t in tokens]


class _P(ExtendDistilledPipeline):
    ing_half, ing_full = [], []  # one latent frame per separate view
    end_half = end_full = None  # patchified end-of-chunk keyframe
    ref_half = ref_full = None  # patchified first-frame latent, appended as a keyframe guide (dropped before decoding)
    def _stage1_video_conditionings(self, dims):
        extra = [] if self.ref_half is None else [VideoConditionByKeyframeIndex(a.anchor_frame_idx, self.ref_half, dims, a.fps)]
        if self.end_half is not None:
            extra.append(VideoConditionByKeyframeIndex(8 * (dims[0] - 1), self.end_half, dims, a.fps, strength=a.end_strength))
        return super()._stage1_video_conditionings(dims) + extra + ingredient_items(self.ing_half, dims)
    _emb = {}
    def _load_text_encoder(self): pass
    def _encode_text(self, p, **kw): return self._emb[p]
    def load(self):
        super().load()
        if self.vae_encoder is None: self._load_vae_encoder()
        if self.upsampler is None: self._load_upsampler()
        from ltx_core_mlx.model.transformer.model import compute_dtype_from_env
        _cd = compute_dtype_from_env()  # LTX2_COMPUTE_DTYPE (default bfloat16 via setdefault above); float32 -> leave the DiT in float32
        if _cd is not None:
            self.dit.set_compute_dtype(_cd)
pipe = _P(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True)
if a.lora:
    pipe._pending_loras = [(os.path.expanduser(p), a.lora_strength) for p in a.lora]
if os.environ.get("LTX25_EMB"):   # LTX25_EMB=<file>: prompt embeddings cached in a file (computed once, loaded by a Mac without the text encoder)
    from ltx25_common import pre_encode_cached
    pre_encode_cached(pipe, prompts, os.environ["LTX25_EMB"])
else:
    pre_encode(pipe, prompts)
CARRY = a.carry
CARRY_AUDIO = carry_audio_tokens(FPS, 8 * (CARRY - 1) + 1)
target = int(round(a.seconds * FPS))
video = audio = half_tail = None
if a.anchor:
    from ltx_core_mlx.utils.image import load_video_frames
    from ltx_pipelines_mlx.retake import encode_video_tensor
    def _ref(enc):  # phase 1 (stage 1 only) never uses the full-size reference: do not encode it (at 2x the size it swapped Mac 1)
        hh = encode_video_tensor(enc, load_video_frames(a.anchor, a.height // 2, a.width // 2, 1))
        return (hh if a.phase == 1 else encode_video_tensor(enc, load_video_frames(a.anchor, a.height, a.width, 1)), hh)
    full, half_ref = pipe.image_conditioner(_ref, free_after=True)
    pipe.ref_full = pipe.video_patchifier.patchify(full)[0]; pipe.ref_half = pipe.video_patchifier.patchify(half_ref)[0]
    mx.eval(pipe.ref_full, pipe.ref_half)
if a.end_anchor:
    from ltx_core_mlx.utils.image import load_video_frames
    from ltx_pipelines_mlx.retake import encode_video_tensor
    def _end(enc):  # phase 1 (stage 1 only) never uses the full-size reference: do not encode it (at 2x the size it swapped Mac 1)
        hh = encode_video_tensor(enc, load_video_frames(a.end_anchor, a.height // 2, a.width // 2, 1))
        return (hh if a.phase == 1 else encode_video_tensor(enc, load_video_frames(a.end_anchor, a.height, a.width, 1)), hh)
    efull, ehalf = pipe.image_conditioner(_end, free_after=True)
    pipe.end_full = pipe.video_patchifier.patchify(efull)[0]; pipe.end_half = pipe.video_patchifier.patchify(ehalf)[0]
    mx.eval(pipe.end_full, pipe.end_half)
if a.ingredient:
    from ltx_core_mlx.utils.image import load_video_frames
    from ltx_pipelines_mlx.retake import encode_video_tensor
    NR = a.msr_frames if a.ingredient_mode == "msr" else 1
    def _clip(p, h, w): return mx.repeat(load_video_frames(p, h, w, 1), NR, axis=2) if NR > 1 else load_video_frames(p, h, w, 1)
    def _views(enc):
        return [(encode_video_tensor(enc, _clip(p, a.height, a.width)),
                 encode_video_tensor(enc, _clip(p, a.height // 2, a.width // 2))) for p in a.ingredient]
    for k_, (full, half_ref) in enumerate(pipe.image_conditioner(_views, free_after=True), 1):
        if a.ingredient_mode == "msr":
            e = msr_slot_embedding(k_).astype(full.dtype).reshape(1, -1, 1, 1, 1); full = full + e; half_ref = half_ref + e
        pipe.ing_full.append(pipe.video_patchifier.patchify(full)[0]); pipe.ing_half.append(pipe.video_patchifier.patchify(half_ref)[0])
    mx.eval(*pipe.ing_full, *pipe.ing_half)
if a.video:  # the source is encoded once per run (encoder freed afterwards), generated chunks are never re-encoded
    from ltx_core_mlx.utils.ffmpeg import probe_video_info
    from ltx_core_mlx.utils.image import load_video_frames
    from ltx_pipelines_mlx.retake import encode_source_audio_latent, encode_video_tensor
    info = probe_video_info(a.video); n = 1 + 8 * ((info.num_frames - 1) // 8)
    def _both(enc):
        return (encode_video_tensor(enc, load_video_frames(a.video, a.height, a.width, n)),
                encode_video_tensor(enc, load_video_frames(a.video, a.height // 2, a.width // 2, n)))
    video, half = pipe.image_conditioner(_both, free_after=True)
    half_tail = half[:, :, -CARRY:]; del half
    audio = encode_source_audio_latent(pipe, a.video, num_frames=n, frame_rate=FPS, has_audio=info.has_audio)
    audio = fit_audio_latent(audio, compute_audio_token_count(n, frame_rate=FPS))
    mx.eval(video, audio, half_tail)
    target += n
i = 0
while video is None or 1 + 8 * (video.shape[2] - 1) < target:
    ck = work / f"chunk_{i:03d}.safetensors"
    s1f = Path(a.s1_dir or work) / f"s1_{i:03d}.safetensors"
    if a.phase == 1 and s1f.exists():
        d = mx.load(str(s1f)); new_v, new_a, half_tail = d["half_view"], d["audio_view"], d["half_tail"]
    elif a.phase != 1 and ck.exists():
        d = mx.load(str(ck)); new_v, new_a, half_tail = d["video"], d["audio"], d["half_tail"]
    else:
        t0 = time.time(); prompt = prompts[min(i, len(prompts) - 1)]
        first = video is None
        frames = 1 + a.chunk_frames if first else 1 + 8 * (CARRY + a.chunk_frames // 8 - 1)
        pipe._carry = None if first else _Carry(
            video_half=pipe.video_patchifier.patchify(half_tail)[0],
            video_full=pipe.video_patchifier.patchify(video[:, :, -CARRY:])[0],
            audio=pipe.audio_patchifier.patchify(audio)[0][:, -CARRY_AUDIO:, :], latent_frames=CARRY)
        res = None
        if a.phase == 2:
            from types import SimpleNamespace
            d1 = mx.load(str(s1f))
            res = SimpleNamespace(video_tokens=d1["video_tokens"], audio_tokens=d1["audio_tokens"], generated_keyframes=None,
                                  latent_dims=tuple(int(x) for x in d1["dims"].tolist()))
        stage1, frames, _, _ = pipe._stage1(prompt, a.height, a.width, frames, frame_rate=FPS, seed=a.seed + i,
                                            stage1_steps=a.stage1_steps, image=None, images=None, prompt_relay=None,
                                            generated_keyframes=0, enable_teacache=False, resume=res)
        half = pipe.video_patchifier.unpatchify(stage1.video_tokens, stage1.latent_dims)
        if a.phase == 1:  # stage 1 only: half-res latents stand in for the video (preview + carry bookkeeping)
            new_v = half; new_a = pipe.audio_patchifier.unpatchify(stage1.audio_tokens)
        else:
            up = pipe._upsample_latent(half)
            extra = [] if first else [_pin_prefix(pipe._carry.video_full, up.shape[3] * up.shape[4])]
            if pipe.ref_full is not None:
                extra.append(VideoConditionByKeyframeIndex(a.anchor_frame_idx, pipe.ref_full, (up.shape[2], up.shape[3], up.shape[4]), FPS))
            if pipe.end_full is not None:
                extra.append(VideoConditionByKeyframeIndex(8 * (up.shape[2] - 1), pipe.end_full, (up.shape[2], up.shape[3], up.shape[4]), FPS, strength=a.end_strength))
            extra += ingredient_items(pipe.ing_full, (up.shape[2], up.shape[3], up.shape[4]))
            new_v, new_a = pipe._stage2(stage1, up, num_frames=frames, frame_rate=FPS, seed=a.seed + i,
                                        stage2_steps=a.stage2_steps, extra_conditionings=extra)
        pipe._carry = None
        half_tail = half[:, :, -CARRY:]
        if not first:
            new_v, new_a = new_v[:, :, CARRY:], new_a[:, :, CARRY_AUDIO:]
        mx.eval(new_v, new_a, half_tail)
        if a.phase == 1:
            mx.eval(stage1.video_tokens, stage1.audio_tokens)
            mx.save_safetensors(str(s1f).replace(".safetensors", ".part.safetensors"), {"video_tokens": stage1.video_tokens, "audio_tokens": stage1.audio_tokens,
                                "dims": mx.array(list(stage1.latent_dims)), "half_view": new_v, "audio_view": new_a, "half_tail": half_tail})
            os.rename(str(s1f).replace(".safetensors", ".part.safetensors"), str(s1f))
        tmp = work / f"chunk_{i:03d}.part.safetensors"
        mx.save_safetensors(str(tmp), {"video": new_v, "audio": new_a, "half_tail": half_tail}); tmp.rename(ck)
        print(f"[long] chunk {i} done in {time.time()-t0:.0f}s", flush=True)
    video = new_v if video is None else mx.concatenate([video, new_v.astype(video.dtype)], axis=2)
    audio = new_a if audio is None else mx.concatenate([audio, new_a.astype(audio.dtype)], axis=2)
    audio = fit_audio_latent(audio, compute_audio_token_count(1 + 8 * (video.shape[2] - 1), frame_rate=FPS))
    mx.eval(video, audio)
    i += 1
if a.phase == 1:
    print(f"[long] phase 1 done: stage-1 tokens s1_NNN + half-res preview chunks in {work}; check, then --phase 2 --s1-dir {work}", flush=True); sys.exit(0)
if a.no_decode:
    print(f"[long] --no-decode: {1 + 8 * (video.shape[2] - 1)} frames of latents saved in {work}; decode them from disk", flush=True); sys.exit(0)
print(f"[long] decoding {1 + 8 * (video.shape[2] - 1)} frames", flush=True)
pipe._decode_and_save_video(video, audio, os.path.expanduser(a.out), frame_rate=FPS)
print(f"[long] Done - {a.out}", flush=True)
