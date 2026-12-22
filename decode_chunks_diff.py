"""Same as decode_chunks_ltx25.py with a selectable video decoder (--decoder conv|diffusion). Decode saved chunk latents (consecutive files in --work-dir, given by --chunks) into one mp4, nothing else."""
import argparse, os, sys
from pathlib import Path
os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16"); os.environ.setdefault("LTX2_VAE_DECODE_BUDGET_GB", "0.15")
import mlx.core as mx
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src")); sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))
MODEL_DIR = Path(os.environ["LTX25_MODEL_DIR"]) if os.environ.get("LTX25_MODEL_DIR") else sorted((Path.home() / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]
ap = argparse.ArgumentParser(); ap.add_argument("--work-dir", required=True); ap.add_argument("--chunks", type=int, nargs="+", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--decoder", default="conv", choices=["conv", "diffusion"]); ap.add_argument("--fps", type=float, default=24.0)
ap.add_argument("--temporal-only", default=None, help="TILE[:OVERLAP] frames (multiples of 8, tile>=16): decode with temporal tiles only, NO spatial tiles (no grid); peak ~ 750 B x tile x H x W")
a = ap.parse_args()
from ltx_core_mlx.utils.positions import compute_audio_token_count
from ltx_pipelines_mlx.distilled import DistilledPipeline
from ltx_pipelines_mlx.extend_distilled import fit_audio_latent
w = Path(a.work_dir).expanduser(); ds = [mx.load(str(w / f"chunk_{k:03d}.safetensors")) for k in a.chunks]
v = mx.concatenate([d["video"] for d in ds], axis=2); au = mx.concatenate([d["audio"].astype(ds[0]["audio"].dtype) for d in ds], axis=2)
au = fit_audio_latent(au, compute_audio_token_count(1 + 8 * (v.shape[2] - 1), frame_rate=a.fps))
if a.temporal_only:
    import ltx_pipelines_mlx.utils.blocks as _blk
    from ltx_core_mlx.model.video_vae.tiling import TilingConfig, TemporalTilingConfig
    _t, _o = (a.temporal_only.split(":") + ["8"])[:2]
    _cfg = TilingConfig(temporal_config=TemporalTilingConfig(int(_t), int(_o)))
    import ltx_core_mlx.model.video_vae.video_vae as _vv
    _vv._compute_decode_tiling = lambda *x, **k: _cfg   # the real decode looks this name up in video_vae.py
    _blk._compute_decode_tiling = lambda *x, **k: _cfg   # only used for the verbose summary line
    print("[decode] temporal-only tiling", _t, "frames, overlap", _o, flush=True)
from ltx_pipelines_mlx.retake import RetakePipeline
pipe = RetakePipeline(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True, distilled=True)
pipe.video_decoder = a.decoder; pipe.video_decoder_block.video_decoder = a.decoder
pipe._decode_and_save_video(v, au, os.path.expanduser(a.out), frame_rate=a.fps)
print("[decode] done", a.out, "decoder =", a.decoder)
