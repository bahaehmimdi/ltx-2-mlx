"""Encode prompt files once with the Gemma 4 text encoder (streamed layer by layer) and keep the embeddings in one file:
    python3.11 make_emb.py <out.safetensors> <prompt file>...    (a Mac without the encoder then runs with LTX25_EMB=<file>)"""
import os, sys
from pathlib import Path
os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src")); sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))
MODEL_DIR = Path(os.environ["LTX25_MODEL_DIR"]) if os.environ.get("LTX25_MODEL_DIR") else sorted((Path.home() / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]
from ltx_pipelines_mlx.extend_distilled import ExtendDistilledPipeline
from ltx25_common import pre_encode_cached
class _P(ExtendDistilledPipeline):
    _emb = {}
pipe = _P(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True)
prompts = [Path(p).expanduser().read_text().strip() for p in sys.argv[2:]]
pre_encode_cached(pipe, list(dict.fromkeys(prompts)), sys.argv[1])
print("[emb] saved", len(set(prompts)), "prompts in", sys.argv[1])
