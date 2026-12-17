"""LTX-2.3 pinkcherry distilled text-to-video, two-stage (half-res -> x2 upscale -> full-res refine), bf16, single Mac,
block streaming, no LoRA. Prompt is read from a file and pre-encoded with Gemma bf16 (streaming)."""
import argparse, hashlib, os, subprocess, sys, time
from pathlib import Path
os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")
import mlx.core as mx
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src")); sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))
MODEL_DIR = ROOT / "models" / "pinkcherry-ltx23-ssd"; EMBED_CACHE = Path.home() / ".cache" / "ltx23_embeds"
ap = argparse.ArgumentParser()
ap.add_argument("--prompt-file", required=True); ap.add_argument("--height", type=int, default=704)
ap.add_argument("--width", type=int, default=1280); ap.add_argument("--frames", type=int, default=241)
ap.add_argument("--fps", type=float, default=24.0); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--stage1-steps", type=int, default=None); ap.add_argument("--stage2-steps", type=int, default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args()
prompt = Path(a.prompt_file).read_text().strip()
key = hashlib.sha1(prompt.encode()).hexdigest()[:12]
if not (EMBED_CACHE / f"{key}.safetensors").exists():
    print("[t2v] Encoding prompt with Gemma bf16...", flush=True)
    if subprocess.run([sys.executable, str(ROOT / "encode_gemma_streaming.py"), prompt]).returncode:
        raise SystemExit("Gemma encoding failed")
from ltx_pipelines_mlx.distilled import DistilledPipeline
class _P(DistilledPipeline):
    def _load_text_encoder(self): pass
    def _encode_text(self, p, **kw):
        d = mx.load(str(EMBED_CACHE / f"{hashlib.sha1(p.encode()).hexdigest()[:12]}.safetensors")); self._cached_embeds = d
        return d["video"], d["audio"]
pipe = _P(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True)
pipe.load(); pipe.dit.set_compute_dtype(mx.bfloat16)
kw = {}
if a.stage1_steps is not None: kw["stage1_steps"] = a.stage1_steps
if a.stage2_steps is not None: kw["stage2_steps"] = a.stage2_steps
t0 = time.time()
print(f"[t2v] {a.frames}f {a.width}x{a.height} seed={a.seed}", flush=True)
video, audio = pipe.generate_two_stage(prompt=prompt, height=a.height, width=a.width, num_frames=a.frames, frame_rate=a.fps, seed=a.seed, **kw)
pipe._decode_and_save_video(video, audio, os.path.expanduser(a.out), frame_rate=a.fps)
print(f"\n[t2v] Done in {time.time()-t0:.1f}s - {a.out}", flush=True)
