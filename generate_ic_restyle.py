"""LTX-2.3 IC-LoRA video-to-video (ReStyle) on the pinkcherry-ltx23-ssd pack, single Mac, block streaming, bf16.

The prompt is pre-encoded with the Gemma bf16 streaming encoder (no full Gemma load), like generate_ramext_ltx.py.
    python3.11 generate_ic_restyle.py --prompt "Make it anime style ..." --reference ref.mp4 \
        --lora ~/models-loras/ltx23-restyle/<file>.safetensors:1.0 --height 896 --width 512 --frames 49 --out out.mp4
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")

import mlx.core as mx

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))

MODEL_DIR = ROOT / "models" / "pinkcherry-ltx23-ssd"
EMBED_CACHE = Path.home() / ".cache" / "ltx23_embeds"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--ref", action="append", default=[], help="path:strength, repeatable (several reference videos)")
    ap.add_argument("--reference-strength", type=float, default=1.0)
    ap.add_argument("--lora", action="append", required=True, help="path:strength")
    ap.add_argument("--height", type=int, default=896)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--frames", type=int, default=49)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--anchor", default=None, help="image pinned on output frame 0 (I2V anchor)")
    ap.add_argument("--stage1-steps", type=int, default=None)
    ap.add_argument("--stage2-steps", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    loras = []
    for s in args.lora:
        p, sc = s.rsplit(":", 1) if ":" in s and s.rsplit(":", 1)[-1].replace(".", "", 1).isdigit() else (s, "1.0")
        loras.append((str(Path(p).expanduser()), float(sc)))

    key = hashlib.sha1(args.prompt.encode()).hexdigest()[:12]
    if not (EMBED_CACHE / f"{key}.safetensors").exists():
        print("[restyle] Encoding prompt with Gemma bf16...", flush=True)
        if subprocess.run([sys.executable, str(ROOT / "encode_gemma_streaming.py"), args.prompt]).returncode:
            raise SystemExit("Gemma encoding failed")
    print(f"[restyle] Embeddings: {key}", flush=True)

    from ltx_pipelines_mlx.ic_lora import ICLoraPipeline

    class _P(ICLoraPipeline):
        def _load_text_encoder(self):
            pass

        def _encode_text(self, prompt, **kw):
            d = mx.load(str(EMBED_CACHE / f"{hashlib.sha1(prompt.encode()).hexdigest()[:12]}.safetensors"))
            self._cached_embeds = d
            return d["video"], d["audio"]

    pipe = _P(model_dir=str(MODEL_DIR), lora_paths=loras, low_memory=True, low_ram_streaming=True)
    t0 = time.time()
    kw = {}
    if args.stage1_steps is not None:
        kw["stage1_steps"] = args.stage1_steps
    if args.stage2_steps is not None:
        kw["stage2_steps"] = args.stage2_steps
    if args.anchor:
        kw["images"] = [(str(Path(args.anchor).expanduser()), 0, 1.0)]
    refs = [(str(Path(p).expanduser()), float(st)) for p, st in (r.rsplit(":", 1) for r in args.ref)]
    if args.reference:
        refs.append((str(Path(args.reference).expanduser()), args.reference_strength))
    pipe.generate_and_save(
        prompt=args.prompt, output_path=os.path.expanduser(args.out),
        video_conditioning=refs,
        height=args.height, width=args.width, num_frames=args.frames, frame_rate=args.fps, seed=args.seed, **kw)
    print(f"\n[restyle] Done in {time.time() - t0:.1f}s - {args.out}", flush=True)


if __name__ == "__main__":
    main()
