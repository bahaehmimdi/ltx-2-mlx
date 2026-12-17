"""Very long LTX-2.3 videos (pinkcherry distilled, bf16, single Mac): chunk after chunk, the tail is carried as
LATENTS (never decoded and re-encoded), the whole clip is decoded once at the end. Each chunk is saved in
--work-dir, so an interrupted run resumes where it stopped."""
import argparse, hashlib, os, subprocess, sys, time
from pathlib import Path
os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")
import mlx.core as mx
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src")); sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))
MODEL_DIR = ROOT / "models" / "pinkcherry-ltx23-ssd"; EMBED_CACHE = Path.home() / ".cache" / "ltx23_embeds"
ap = argparse.ArgumentParser()
ap.add_argument("--prompt-file", action="append", required=True, help="one per chunk, the last one repeats")
ap.add_argument("--seconds", type=float, required=True); ap.add_argument("--chunk-frames", type=int, default=240)
ap.add_argument("--height", type=int, default=704); ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--video", help="source tail to continue (8k+1 frames, size on the 64 grid); --seconds counts the NEW video")
ap.add_argument("--fps", type=float, default=24.0); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--work-dir", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
FPS = a.fps
if a.chunk_frames % 8:
    raise SystemExit("--chunk-frames must be a multiple of 8")
work = Path(a.work_dir).expanduser(); work.mkdir(parents=True, exist_ok=True)
prompts = [Path(p).expanduser().read_text().strip() for p in a.prompt_file]
def embed_path(p): return EMBED_CACHE / f"{hashlib.sha1(p.encode()).hexdigest()[:12]}.safetensors"
for p in prompts:  # encode every prompt before the video model is loaded
    if not embed_path(p).exists() and subprocess.run([sys.executable, str(ROOT / "encode_gemma_streaming.py"), p]).returncode:
        raise SystemExit("Gemma encoding failed")
from ltx_core_mlx.utils.positions import compute_audio_token_count
from ltx_pipelines_mlx.extend_distilled import (ExtendDistilledPipeline, _Carry, _pin_prefix, carry_audio_tokens,
                                                carry_latent_frames, fit_audio_latent)
class _P(ExtendDistilledPipeline):
    def _load_text_encoder(self): pass
    def load(self):
        super().load()
        if self.vae_encoder is None: self._load_vae_encoder()
        if self.upsampler is None: self._load_upsampler()
        self.dit.set_compute_dtype(mx.bfloat16)
    def _encode_text(self, p, **kw):
        d = mx.load(str(embed_path(p))); self._cached_embeds = d
        return d["video"], d["audio"]
pipe = _P(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True)
CARRY, CARRY_AUDIO = carry_latent_frames(), carry_audio_tokens(FPS)
target = int(round(a.seconds * FPS))
video = audio = half_tail = None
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
    if ck.exists():
        d = mx.load(str(ck)); new_v, new_a, half_tail = d["video"], d["audio"], d["half_tail"]
    else:
        t0 = time.time(); prompt = prompts[min(i, len(prompts) - 1)]
        first = video is None
        frames = 1 + a.chunk_frames if first else 1 + 8 * (CARRY + a.chunk_frames // 8 - 1)
        pipe._carry = None if first else _Carry(
            video_half=pipe.video_patchifier.patchify(half_tail)[0],
            video_full=pipe.video_patchifier.patchify(video[:, :, -CARRY:])[0],
            audio=pipe.audio_patchifier.patchify(audio)[0][:, -CARRY_AUDIO:, :], latent_frames=CARRY)
        stage1, frames, _, _ = pipe._stage1(prompt, a.height, a.width, frames, frame_rate=FPS, seed=a.seed + i,
                                            stage1_steps=None, image=None, images=None, prompt_relay=None,
                                            generated_keyframes=0, enable_teacache=False)
        half = pipe.video_patchifier.unpatchify(stage1.video_tokens, stage1.latent_dims)
        up = pipe._upsample_latent(half)
        extra = [] if first else [_pin_prefix(pipe._carry.video_full, up.shape[3] * up.shape[4])]
        new_v, new_a = pipe._stage2(stage1, up, num_frames=frames, frame_rate=FPS, seed=a.seed + i,
                                    stage2_steps=None, extra_conditionings=extra)
        pipe._carry = None
        half_tail = half[:, :, -CARRY:]
        if not first:
            new_v, new_a = new_v[:, :, CARRY:], new_a[:, :, CARRY_AUDIO:]
        mx.eval(new_v, new_a, half_tail)
        tmp = work / f"chunk_{i:03d}.part.safetensors"
        mx.save_safetensors(str(tmp), {"video": new_v, "audio": new_a, "half_tail": half_tail}); tmp.rename(ck)
        print(f"[long] chunk {i} done in {time.time()-t0:.0f}s", flush=True)
    video = new_v if video is None else mx.concatenate([video, new_v.astype(video.dtype)], axis=2)
    audio = new_a if audio is None else mx.concatenate([audio, new_a.astype(audio.dtype)], axis=2)
    audio = fit_audio_latent(audio, compute_audio_token_count(1 + 8 * (video.shape[2] - 1), frame_rate=FPS))
    mx.eval(video, audio)
    i += 1
print(f"[long] decoding {1 + 8 * (video.shape[2] - 1)} frames", flush=True)
pipe._decode_and_save_video(video, audio, os.path.expanduser(a.out), frame_rate=FPS)
print(f"[long] Done - {a.out}", flush=True)
