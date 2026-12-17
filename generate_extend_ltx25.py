"""Extend a clip with LTX-2.5 distilled (two-stage, bf16, single Mac, block streaming).
Only the source's last --ref-frames frames are VAE-encoded (memory), the output is that tail followed by the new frames."""
import argparse, os, sys, time
from pathlib import Path
os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")
import mlx.core as mx
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src")); sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))
MODEL_DIR = sorted((Path.home() / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]
ap = argparse.ArgumentParser()
ap.add_argument("--prompt-file", required=True); ap.add_argument("--video", required=True, help="reference tail clip, 8k+1 frames")
ap.add_argument("--add-frames", type=int, default=240, help="multiple of 8"); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", required=True)
a = ap.parse_args()
if a.add_frames % 8:
    raise SystemExit("--add-frames must be a multiple of 8")
prompt = Path(a.prompt_file).read_text().strip()
from ltx_pipelines_mlx.extend_distilled import ExtendDistilledPipeline
def pre_encode(pipe, prompts):  # LTX-2.5 encodes with the pack's own Gemma 4, freed before the DiT runs
    pipe.prompt_encoder.load()
    for p in prompts:
        pipe._emb[p] = pipe.prompt_encoder.encode(p); mx.eval(*pipe._emb[p])
    pipe.prompt_encoder.free(); mx.clear_cache()
class _P(ExtendDistilledPipeline):
    _emb = {}
    def _load_text_encoder(self): pass
    def _encode_text(self, p, **kw): return self._emb[p]
    def load(self):  # load after the source is encoded (the encoder is freed there), then force bf16 compute
        super().load(); self.dit.set_compute_dtype(mx.bfloat16)
pipe = _P(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True)
pre_encode(pipe, [prompt])
t0 = time.time()
print(f"[extend] +{a.add_frames}f from {a.video} seed={a.seed}", flush=True)
video, audio = pipe.extend_from_video(prompt, a.video, a.add_frames // 8, seed=a.seed)
pipe._decode_and_save_video(video, audio, os.path.expanduser(a.out), frame_rate=pipe.source_frame_rate)
print(f"\n[extend] Done in {time.time()-t0:.1f}s - {a.out}", flush=True)
