"""LTX-2.3 tensor-parallel generation — started on both Macs by mlx.launch (run_tp.sh).

    ~/mlx-tp/run_tp.sh ltx-2-mlx/generate_tp_ltx.py @@prompt "mila walking in Paris" @@out mila.mp4

Rank 0: pipeline driver (text encoder, scheduler, VAE decode, audio).
         Before each DiT step, sends inputs to rank 1 via tp.send.
Rank 1: receives inputs via tp.serve, runs the same DiT forward.
         tp.all_sum inside each TPBlock keeps both ranks in lockstep.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path.home() / "mlx-tp"))
import tp  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))

MODEL_DIR = ROOT / "models" / "pinkcherry-ltx23-ssd"
MILA_LORA = str(Path.home() / "Documents" / "mila_ltx23_lora.safetensors")
EMBED_CACHE = Path.home() / ".cache" / "ltx23_embeds"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=704)
    ap.add_argument("--frames", type=int, default=121)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="tp_ltx.mp4")
    ap.add_argument("--ckpt", default=str(MODEL_DIR / "transformer-distilled-1.1.safetensors"))
    ap.add_argument("--lora", action="append", default=[])
    ap.add_argument("--frac", type=float, default=None)
    ap.add_argument("--tag", default=None, help="Pre-computed shard tag (skip prepare)")
    ap.add_argument("--no-mila", action="store_true", help="Skip default Mila LoRA")
    ap.add_argument("--skip-stage2", action="store_true", help="Skip upscale stage 2")
    return ap.parse_args()


def _parse_loras(args):
    loras = []
    if not args.no_mila:
        loras.append((MILA_LORA, 1.0))
    for s in args.lora:
        if ":" in s and s.rsplit(":", 1)[-1].replace(".", "", 1).isdigit():
            p, sc = s.rsplit(":", 1)
        else:
            p, sc = s, "1.0"
        loras.append((str(Path(p).expanduser()), float(sc)))
    return loras


def run_rank0(args):
    import tp_ltx23
    from ltx_core_mlx.model.transformer.model import LTXModelConfig
    from ltx_pipelines_mlx.ic_lora import ICLoraPipeline

    ckpt = Path(args.ckpt).expanduser()
    loras = _parse_loras(args)

    if args.frac is not None:
        tp.FRAC0 = args.frac

    # Prepare shards (idempotent)
    tag = args.tag or tp_ltx23.prepare(ckpt, loras, args.frac)
    r0_dir = tp_ltx23.RANK0_DIR / tag

    tp.start_swap_watchdog()

    # Build TP model (non-block weights + block provider)
    config = LTXModelConfig.from_checkpoint_dir(MODEL_DIR)
    tp_model = tp_ltx23.build_tp_model(r0_dir, rank=0, config=config)
    print(f"[tp] Rank 0 model ready, MLX active: {mx.get_active_memory() / 2**30:.1f} GB", flush=True)

    class _TPPipeline(ICLoraPipeline):
        """TP-aware pipeline: cached embeddings + TP→streaming handoff for stage 2."""

        _embed_cache = None  # set by caller: (video_embeds, audio_embeds) or None

        def _fuse_loras(self):
            pass  # LoRAs already fused into TP shards; stage 2 attaches via BlockLoraSource

        def _load_text_encoder(self):
            pass

        def _encode_text(self, prompt):
            assert self._embed_cache is not None, "embeddings must be pre-cached"
            return self._embed_cache

        def _reload_clean_transformer(self):
            wrapper = self.dit
            if hasattr(wrapper, 'stop_tp'):
                wrapper.stop_tp()
                print("[tp] Rank 1 released for stage 2", flush=True)
            # Free TP inner model RAM
            wrapper.replace_inner(None)
            from ltx_core_mlx.utils.memory import aggressive_cleanup
            aggressive_cleanup()
            # Load clean streaming model
            transformer_path = self._resolve_safetensors(self.model_dir, "transformer-distilled")
            if not transformer_path.exists():
                transformer_path = self.model_dir / "transformer-distilled-1.1.safetensors"
            clean = self._load_transformer_with_optional_streaming(transformer_path)
            wrapper.replace_inner(clean)
            # Attach LoRA sources to streaming wrapper for stage 2
            if self._lora_paths:
                from ltx_core_mlx.loader.block_streaming import BlockLoraSource
                from ltx_core_mlx.loader import (
                    LTXV_LORA_BLOCK_PREFIX,
                    LTXV_LORA_COMFY_RENAMING_MAP,
                )
                sources = list(object.__getattribute__(clean, "_lora_sources"))
                for lora_path, strength in self._lora_paths:
                    sources.append(BlockLoraSource(
                        lora_path,
                        block_prefix=LTXV_LORA_BLOCK_PREFIX,
                        strength=strength,
                        sd_ops=LTXV_LORA_COMFY_RENAMING_MAP,
                    ))
                object.__setattr__(clean, "_lora_sources", sources)
                print(f"[tp] Stage 2: {len(self._lora_paths)} LoRA(s) attached", flush=True)
            print(f"[tp] Streaming model loaded for stage 2", flush=True)

    pipe = _TPPipeline(
        model_dir=str(MODEL_DIR),
        lora_paths=loras,  # fused into TP shards for stage 1, attached to streaming for stage 2
        low_memory=True,
        low_ram_streaming=True,
    )
    pipe.dit = tp_model

    import hashlib, subprocess
    embed_key = hashlib.sha1(args.prompt.encode()).hexdigest()[:12]
    embed_path = EMBED_CACHE / f"{embed_key}.safetensors"
    if not embed_path.exists():
        print(f"[tp] No cached embeddings ({embed_key}), encoding with Gemma bf16...", flush=True)
        enc_script = str(ROOT / "encode_tp_gemma.py")
        ret = subprocess.run([sys.executable, enc_script, args.prompt])
        if ret.returncode != 0:
            raise SystemExit(f"[tp] Gemma encoding failed (exit {ret.returncode})")
        if not embed_path.exists():
            raise SystemExit(f"[tp] Encoding finished but cache not found: {embed_path}")
    cached = mx.load(str(embed_path))
    pipe._embed_cache = (cached["video"], cached["audio"])
    print(f"[tp] Embeddings from cache ({embed_key})", flush=True)

    print(f"[tp] Pipeline ready", flush=True)

    out_path = os.path.expanduser(args.out)
    print(f"[tp] Generating: {args.frames}f {args.height}x{args.width}, seed={args.seed}", flush=True)

    t0 = time.time()
    pipe.generate_and_save(
        prompt=args.prompt,
        video_conditioning=[],
        height=args.height,
        width=args.width,
        num_frames=args.frames,
        frame_rate=args.fps,
        seed=args.seed,
        output_path=out_path,
        keep_lora_stage2=False,  # release TP, reload clean streaming for stage 2
        skip_stage_2=args.skip_stage2,
    )
    total = time.time() - t0

    if hasattr(tp_model, 'stop_tp'):
        tp_model.stop_tp()
    print(f"\n[tp] Done in {total:.1f}s — {out_path}", flush=True)


def run_rank1(args):
    import tp_ltx23
    from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig
    import dataclasses

    ckpt = Path(args.ckpt).expanduser()
    loras = _parse_loras(args)

    if args.frac is not None:
        tp.FRAC0 = args.frac

    tag = args.tag or tp_ltx23._tag(ckpt, loras, tp.FRAC0)
    r1_dir = Path.home() / tp_ltx23.RANK1_DIR / tag

    config = LTXModelConfig.from_checkpoint_dir(Path.home() / "ltx-2-mlx" / "models" / "pinkcherry-ltx23-ssd")
    # Build with 1 physical block to save RAM, but restore num_layers=48
    # so the block_provider loop iterates all 48 blocks
    build_config = dataclasses.replace(config, num_layers=1)
    model = LTXModel(build_config)
    model.config = config  # restore real num_layers for block_provider loop

    # Load non-block weights
    nb = mx.load(str(r1_dir / "non_block.safetensors"))
    remapped = {}
    for k, v in nb.items():
        clean = tp_ltx23._remap_key(k)
        for pfx in ("model.diffusion_model.", "transformer."):
            if clean.startswith(pfx):
                clean = clean[len(pfx):]
                break
        remapped[clean] = v
    model.load_weights(list(remapped.items()), strict=False)
    del nb, remapped
    mx.eval(model.parameters())

    bp = tp_ltx23.make_tp_block_provider(r1_dir, rank=1, config=config)
    print(f"[tp] Rank 1 ready, MLX active: {mx.get_active_memory() / 2**30:.1f} GB", flush=True)

    def handle_step(meta, arrays):
        kwargs = tp_ltx23.unpack_model_inputs(meta, arrays)
        kwargs["block_provider"] = bp
        model(**kwargs)

    tp.serve({"step": handle_step})


def main():
    args = parse_args()
    tp.init()
    r = tp.rank()
    print(f"[tp] rank {r} started (world={tp.size()})", flush=True)

    try:
        if r == 0:
            run_rank0(args)
        else:
            run_rank1(args)
    except Exception as e:
        print(f"[tp] rank {r} error: {e}", flush=True)
        import traceback
        traceback.print_exc()
        raise
    finally:
        if r == 0:
            try:
                tp.stop()
            except Exception:
                pass


if __name__ == "__main__":
    main()
