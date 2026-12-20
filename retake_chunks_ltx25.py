"""Repaint a time region of an already generated long video, straight from the saved chunk LATENTS (no decode/re-encode).
Context latents before/after the region stay frozen; the region is regenerated (distilled, single stage, full res)."""
import argparse, os, sys
from pathlib import Path
os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")
import mlx.core as mx
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src")); sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))
MODEL_DIR = sorted((Path.home() / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]
ap = argparse.ArgumentParser()
ap.add_argument("--work-dir", required=True); ap.add_argument("--first-chunk", type=int, required=True, help="first chunk used (context)")
ap.add_argument("--last-chunk", type=int, required=True, help="last chunk used (context)")
ap.add_argument("--region-first", type=int, required=True, help="first chunk repainted"); ap.add_argument("--region-last", type=int, required=True)
ap.add_argument("--ctx-frames", type=int, default=3, help="latent frames kept frozen around the region (taken from the neighbouring chunks)")
ap.add_argument("--prompt-file", required=True); ap.add_argument("--lora", action="append", default=[])
ap.add_argument("--height", type=int, default=1280); ap.add_argument("--width", type=int, default=704)
ap.add_argument("--fps", type=float, default=24.0); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--out", required=True)
a = ap.parse_args()
FPS = a.fps
work = Path(a.work_dir).expanduser()
from ltx_core_mlx.utils.positions import compute_audio_token_count
from ltx_pipelines_mlx.retake import RetakePipeline
from ltx_pipelines_mlx.extend_distilled import fit_audio_latent
from ltx25_common import pre_encode
class _P(RetakePipeline):
    _emb = {}
    def _load_text_encoder(self): pass
    def _encode_prompts(self, *prompts): return [self._emb[p] for p in prompts]
    def load(self):
        super().load()
        if self.vae_encoder is None: self._load_vae_encoder()
        if self.upsampler is None: self._load_upsampler()
pipe = _P(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True, distilled=True)
pipe._pending_loras = [(os.path.expanduser(p), 1.0) for p in a.lora]
prompt = Path(a.prompt_file).expanduser().read_text().strip()
pre_encode(pipe, [prompt])
vids, auds, bounds = [], [], []
n = 0
for k in range(a.first_chunk, a.last_chunk + 1):
    d = mx.load(str(work / f"chunk_{k:03d}.safetensors"))
    vids.append(d["video"]); auds.append(d["audio"]); bounds.append((k, n, n + d["video"].shape[2])); n += d["video"].shape[2]
src_v = mx.concatenate(vids, axis=2)
src_a = mx.concatenate([x.astype(auds[0].dtype) for x in auds], axis=2)
rb = {k: (s, e) for k, s, e in bounds}
start = rb[a.region_first][0]; end = rb[a.region_last][1]
# context: keep ctx frames before/after (cut the clip so it begins ctx frames before the region and ends ctx after)
c0 = max(0, start - a.ctx_frames); c1 = min(n, end + a.ctx_frames)
src_v = src_v[:, :, c0:c1]
start -= c0; end -= c0
F = src_v.shape[2]; nf = 1 + 8 * (F - 1)
src_a = fit_audio_latent(src_a, compute_audio_token_count(1 + 8 * (n - 1), frame_rate=FPS))
# audio: same slice proportionally
tot = src_a.shape[2]; a0 = round(tot * c0 / n); a1 = round(tot * c1 / n)
src_a = fit_audio_latent(src_a[:, :, a0:a1], compute_audio_token_count(nf, frame_rate=FPS))
print(f"[retake] latent frames {F} (pixel {nf}), region {start}-{end}", flush=True)
v, au = pipe.retake(prompt=prompt, source_video_latent=src_v, source_audio_latent=src_a, start_frame=start, end_frame=end,
                    height=a.height, width=a.width, num_frames=nf, frame_rate=FPS, seed=a.seed, regenerate_audio=True)
mx.eval(v, au)
pipe._decode_and_save_video(v, au, os.path.expanduser(a.out), frame_rate=FPS)
print("[retake] done", a.out, flush=True)
