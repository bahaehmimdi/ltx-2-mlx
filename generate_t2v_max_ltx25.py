"""LTX-2.5 distilled text-to-video, two-stage (half-res -> x2 upscale -> full-res refine), bf16, single Mac,
block streaming, no LoRA. Prompt is read from a file and pre-encoded with Gemma bf16 (streaming)."""
import argparse, os, sys, time
from pathlib import Path
os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")
import mlx.core as mx
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src")); sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))
MODEL_DIR = sorted((Path.home() / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]
ap = argparse.ArgumentParser()
ap.add_argument("--prompt-file", required=True); ap.add_argument("--height", type=int, default=704)
ap.add_argument("--width", type=int, default=1280); ap.add_argument("--frames", type=int, default=241)
ap.add_argument("--fps", type=float, default=24.0); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--stage1-steps", type=int, default=None); ap.add_argument("--stage2-steps", type=int, default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args()
prompt = Path(a.prompt_file).read_text().strip()
from ltx_pipelines_mlx.distilled import DistilledPipeline
def pre_encode(pipe, prompts):  # LTX-2.5 encodes with the pack's own Gemma 4, freed before the DiT runs
    pipe.prompt_encoder.load()
    for p in prompts:
        pipe._emb[p] = pipe.prompt_encoder.encode(p); mx.eval(*pipe._emb[p])
    pipe.prompt_encoder.free(); mx.clear_cache()
class _P(DistilledPipeline):
    _emb = {}
    def _load_text_encoder(self): pass
    def _encode_text(self, p, **kw): return self._emb[p]
    def load(self):
        super().load(); self.dit.set_compute_dtype(mx.bfloat16)
pipe = _P(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True)
pre_encode(pipe, [prompt])
kw = {}
if a.stage1_steps is not None: kw["stage1_steps"] = a.stage1_steps
if a.stage2_steps is not None: kw["stage2_steps"] = a.stage2_steps
t0 = time.time()
print(f"[t2v] {a.frames}f {a.width}x{a.height} seed={a.seed}", flush=True)
video, audio = pipe.generate_two_stage(prompt=prompt, height=a.height, width=a.width, num_frames=a.frames, frame_rate=a.fps, seed=a.seed, **kw)
pipe._decode_and_save_video(video, audio, os.path.expanduser(a.out), frame_rate=a.fps)
print(f"\n[t2v] Done in {time.time()-t0:.1f}s - {a.out}", flush=True)
