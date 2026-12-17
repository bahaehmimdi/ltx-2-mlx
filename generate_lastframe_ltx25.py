"""LTX-2.5 (distilled, bf16, single Mac) long video: every segment is image-to-video from the LAST FRAME of the
previous one, and always gets the same reference latent (first frame of --ref). Segments are saved in --work-dir
(mp4 + last frame), so rerunning with a larger --segments continues where it stopped."""
import argparse, os, subprocess, sys, time
from pathlib import Path
os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")
import mlx.core as mx
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src")); sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))
MODEL_DIR = sorted((Path.home() / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]
ap = argparse.ArgumentParser()
ap.add_argument("--prompt-file", action="append", required=True, help="one per segment, the last one repeats")
ap.add_argument("--start", required=True, help="video whose LAST frame starts segment 0")
ap.add_argument("--ref", required=True, help="video whose FIRST frame is the reference latent of every segment")
ap.add_argument("--segments", type=int, default=1); ap.add_argument("--frames", type=int, default=145, help="8k+1 per segment")
ap.add_argument("--height", type=int, default=1280); ap.add_argument("--width", type=int, default=704)
ap.add_argument("--fps", type=float, default=30.0); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--work-dir", required=True)
a = ap.parse_args()
if a.frames % 8 != 1:
    raise SystemExit("--frames must be 8k+1")
work = Path(a.work_dir).expanduser(); work.mkdir(parents=True, exist_ok=True)
prompts = [Path(p).expanduser().read_text().strip() for p in a.prompt_file]
from ltx_core_mlx.conditioning.types.keyframe_cond import VideoConditionByKeyframeIndex
from ltx_core_mlx.utils.image import load_video_frames
from ltx_pipelines_mlx.extend_distilled import ExtendDistilledPipeline
from ltx_pipelines_mlx.retake import encode_video_tensor
from ltx25_common import pre_encode
REF_IDX = -8  # pixel position of the reference, just before the segment


def last_frame(video, png):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-1", "-i", str(video), "-update", "1", str(png)], check=True)


class _P(ExtendDistilledPipeline):  # no carry is ever set: only its helpers are used
    ref_half = None
    def _stage1_video_conditionings(self, dims):
        return super()._stage1_video_conditionings(dims) + [VideoConditionByKeyframeIndex(REF_IDX, self.ref_half, dims, a.fps)]
    _emb = {}
    def _load_text_encoder(self): pass
    def _encode_text(self, p, **kw): return self._emb[p]
    def load(self):
        super().load()
        if self.vae_encoder is None: self._load_vae_encoder()
        if self.upsampler is None: self._load_upsampler()
        self.dit.set_compute_dtype(mx.bfloat16)


pipe = _P(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True)
pre_encode(pipe, prompts)
def _ref(enc):
    return (encode_video_tensor(enc, load_video_frames(a.ref, a.height, a.width, 1)),
            encode_video_tensor(enc, load_video_frames(a.ref, a.height // 2, a.width // 2, 1)))
full, half_ref = pipe.image_conditioner(_ref, free_after=True)
ref_full = pipe.video_patchifier.patchify(full)[0]; pipe.ref_half = pipe.video_patchifier.patchify(half_ref)[0]
mx.eval(ref_full, pipe.ref_half)

image = work / "start.png"
if not image.exists():
    last_frame(a.start, image)
for i in range(a.segments):
    out, nxt = work / f"seg_{i:03d}.mp4", work / f"seg_{i:03d}_last.png"
    if not (out.exists() and nxt.exists()):
        t0 = time.time()
        stage1, frames, _, _ = pipe._stage1(prompts[min(i, len(prompts) - 1)], a.height, a.width, a.frames, frame_rate=a.fps,
                                            seed=a.seed + i, stage1_steps=None, image=str(image), images=None,
                                            prompt_relay=None, generated_keyframes=0, enable_teacache=False)
        up = pipe._upsample_latent(pipe.video_patchifier.unpatchify(stage1.video_tokens, stage1.latent_dims))
        video, audio = pipe._stage2(stage1, up, num_frames=frames, frame_rate=a.fps, seed=a.seed + i, stage2_steps=None,
                                    extra_conditionings=[VideoConditionByKeyframeIndex(
                                        REF_IDX, ref_full, (up.shape[2], up.shape[3], up.shape[4]), a.fps)])
        mx.eval(video, audio)
        pipe._decode_and_save_video(video, audio, str(out), frame_rate=a.fps)
        last_frame(out, nxt)
        print(f"[lastframe] segment {i} done in {time.time()-t0:.0f}s", flush=True)
    image = nxt
