"""Extend a clip with LTX-2.3 pinkcherry distilled (two-stage, bf16, single Mac, block streaming).
Only the source's last --ref-frames frames are VAE-encoded (memory), the output is that tail followed by the new frames."""
import argparse, hashlib, os, subprocess, sys, time
from pathlib import Path
os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")
import mlx.core as mx
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src")); sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))
MODEL_DIR = ROOT / "models" / "pinkcherry-ltx23-ssd"; EMBED_CACHE = Path.home() / ".cache" / "ltx23_embeds"
ap = argparse.ArgumentParser()
ap.add_argument("--prompt-file", required=True); ap.add_argument("--video", required=True, help="reference tail clip, 8k+1 frames")
ap.add_argument("--add-frames", type=int, default=240, help="multiple of 8"); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", required=True)
a = ap.parse_args()
if a.add_frames % 8:
    raise SystemExit("--add-frames must be a multiple of 8")
prompt = Path(a.prompt_file).read_text().strip()
key = hashlib.sha1(prompt.encode()).hexdigest()[:12]
if not (EMBED_CACHE / f"{key}.safetensors").exists():
    if subprocess.run([sys.executable, str(ROOT / "encode_gemma_streaming.py"), prompt]).returncode:
        raise SystemExit("Gemma encoding failed")
from ltx_pipelines_mlx.extend_distilled import ExtendDistilledPipeline
class _P(ExtendDistilledPipeline):
    def _load_text_encoder(self): pass
    def load(self):  # load after the source is encoded (the encoder is freed there), then force bf16 compute
        super().load(); self.dit.set_compute_dtype(mx.bfloat16)
    def _encode_text(self, p, **kw):
        d = mx.load(str(EMBED_CACHE / f"{hashlib.sha1(p.encode()).hexdigest()[:12]}.safetensors")); self._cached_embeds = d
        return d["video"], d["audio"]
pipe = _P(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True)
t0 = time.time()
print(f"[extend] +{a.add_frames}f from {a.video} seed={a.seed}", flush=True)
video, audio = pipe.extend_from_video(prompt, a.video, a.add_frames // 8, seed=a.seed)
pipe._decode_and_save_video(video, audio, os.path.expanduser(a.out), frame_rate=pipe.source_frame_rate)
print(f"\n[extend] Done in {time.time()-t0:.1f}s - {a.out}", flush=True)
