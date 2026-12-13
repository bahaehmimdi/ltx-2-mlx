"""LTX-2.3 tensor-parallel generation — started on both Macs by mlx.launch (run_tp.sh).

    ~/mlx-tp/run_tp.sh ltx-2-mlx/generate_tp_ltx.py @@prompt "mila walking in Paris" @@out mila.mp4

Rank 0: pipeline driver (text encoder, scheduler, VAE decode, audio).
         Before each DiT step, sends inputs to rank 1 via tp.send.
Rank 1: receives inputs via tp.serve, runs the same DiT forward.
         tp.all_sum inside each TPBlock keeps both ranks in lockstep.
"""
from __future__ import annotations

import argparse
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
    import hashlib
    import subprocess

    import tp_ltx23
    from ltx_core_mlx.model.transformer.model import LTXModelConfig
    from ltx_pipelines_mlx.distilled import DistilledPipeline

    # Purge both Macs until RAM is free
    def _free_gb(host=None):
        cmd = "vm_stat | grep 'Pages free'"
        if host:
            out = subprocess.run(["ssh", host, cmd], capture_output=True,
                                 text=True, timeout=10).stdout
        else:
            out = subprocess.run(["bash", "-c", cmd], capture_output=True,
                                 text=True, timeout=10).stdout
        for line in out.strip().splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                return int(parts[1].strip().rstrip(".")) * 16384 / (1 << 30)
        return 0

    for attempt in range(3):
        subprocess.run(["sudo", "purge"], capture_output=True, timeout=10)
        subprocess.run(["ssh", "drawthings-mac", "sudo purge"],
                       capture_output=True, timeout=10)
        local_free = _free_gb()
        remote_free = _free_gb("drawthings-mac")
        print(f"[tp] RAM purge {attempt+1} — local: {local_free:.1f} GB, "
              f"remote: {remote_free:.1f} GB", flush=True)
        if local_free >= 10 and remote_free >= 8:
            break
        import time as _t; _t.sleep(2)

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

    class _TPPipeline(DistilledPipeline):
        """TP-aware distilled pipeline: cached embeddings, TP stage 1, streaming stage 2."""

        _tp_loras = []  # (path, strength) for stage 2 BlockLoraSource

        def _load_text_encoder(self):
            pass

        def _encode_text(self, prompt):
            key = hashlib.sha1(prompt.encode()).hexdigest()[:12]
            p = EMBED_CACHE / f"{key}.safetensors"
            if not p.exists():
                raise FileNotFoundError(f"No cached embeddings for hash {key}")
            cached = mx.load(str(p))
            return cached["video"], cached["audio"]

        def load(self):
            self._load_vae_encoder()
            if self.upsampler is None:
                self._load_upsampler()
            self._loaded = True

        def _swap_to_streaming(self):
            """Replace TP model with streaming model + LoRA for stage 2."""
            from ltx_core_mlx.model.transformer.model import X0Model
            from ltx_core_mlx.utils.memory import aggressive_cleanup

            if hasattr(self.dit, 'stop_tp'):
                self.dit.stop_tp()
                print("[tp] Rank 1 released for stage 2", flush=True)
            if hasattr(self.dit, 'replace_inner'):
                self.dit.replace_inner(None)
            else:
                self.dit = None
            aggressive_cleanup()

            self.dit = self._load_transformer_with_optional_streaming(
                self._resolve_distilled_transformer(self.model_dir)
            )

            if self._tp_loras:
                from ltx_core_mlx.loader.block_streaming import BlockLoraSource
                from ltx_core_mlx.loader import (
                    LTXV_LORA_BLOCK_PREFIX,
                    LTXV_LORA_COMFY_RENAMING_MAP,
                )
                sources = list(object.__getattribute__(self.dit, "_lora_sources"))
                for lora_path, strength in self._tp_loras:
                    sources.append(BlockLoraSource(
                        lora_path,
                        block_prefix=LTXV_LORA_BLOCK_PREFIX,
                        strength=strength,
                        sd_ops=LTXV_LORA_COMFY_RENAMING_MAP,
                    ))
                object.__setattr__(self.dit, "_lora_sources", sources)
                print(f"[tp] Stage 2: {len(self._tp_loras)} LoRA(s) attached", flush=True)
            print(f"[tp] Streaming model loaded for stage 2", flush=True)
            return X0Model(self.dit)

        def generate_two_stage(self, prompt, height=480, width=704,
                               num_frames=97, *, frame_rate, seed=42,
                               stage1_steps=None, stage2_steps=None, **kw):
            from ltx_pipelines_mlx._base import resolve_distilled_nag

            nag = resolve_distilled_nag(None, None, type(self).__name__)

            # Stage 1 runs on TP model (LoRA fused into shards)
            stage1_result, num_frames, height, width = self._stage1(
                prompt, height, width, num_frames,
                frame_rate=frame_rate, seed=seed,
                stage1_steps=stage1_steps,
                image=kw.get("image"), images=kw.get("images"),
                prompt_relay=None, generated_keyframes=0,
                enable_teacache=False,
                nag=nag,
            )
            print(f"[tp] Stage 1 complete", flush=True)

            video_half = self.video_patchifier.unpatchify(
                stage1_result.video_tokens, stage1_result.latent_dims)
            video_upscaled = self._upsample_latent(video_half)
            print(f"[tp] Upscale complete", flush=True)

            # Stage 2 also on TP (LoRA already fused in shards)
            print(f"[tp] Stage 2 on TP (same model)", flush=True)
            video, audio = self._stage2(
                stage1_result, video_upscaled,
                num_frames=num_frames, frame_rate=frame_rate,
                seed=seed, stage2_steps=stage2_steps,
                extra_conditionings=[],
            )
            print(f"[tp] Stage 2 complete", flush=True)

            # Release rank 1 after both stages
            if hasattr(self.dit, 'stop_tp'):
                self.dit.stop_tp()
                print("[tp] Rank 1 released", flush=True)

            return video, audio

    pipe = _TPPipeline(
        model_dir=str(MODEL_DIR),
        low_memory=True,
        low_ram_streaming=True,
    )
    pipe.dit = tp_model
    pipe._tp_loras = loras

    # Pre-encode prompt (positive only — distilled has no CFG)
    embed_key = hashlib.sha1(args.prompt.encode()).hexdigest()[:12]
    if not (EMBED_CACHE / f"{embed_key}.safetensors").exists():
        print(f"[tp] Encoding prompt with Gemma bf16...", flush=True)
        enc_script = str(ROOT / "encode_tp_gemma.py")
        ret = subprocess.run([sys.executable, enc_script, args.prompt])
        if ret.returncode != 0:
            raise SystemExit(f"[tp] Gemma encoding failed (exit {ret.returncode})")
        subprocess.run(["sudo", "purge"], capture_output=True, timeout=10)
        print(f"[tp] Local memory purged after Gemma", flush=True)
    print(f"[tp] Embeddings ready: {embed_key}", flush=True)

    print(f"[tp] Pipeline ready", flush=True)

    out_path = os.path.expanduser(args.out)
    print(f"[tp] Generating: {args.frames}f {args.height}x{args.width}, seed={args.seed}", flush=True)

    t0 = time.time()
    video_latent, audio_latent = pipe.generate_two_stage(
        prompt=args.prompt,
        height=args.height,
        width=args.width,
        num_frames=args.frames,
        frame_rate=args.fps,
        seed=args.seed,
    )

    # Decode + save
    from ltx_core_mlx.utils.memory import aggressive_cleanup
    if pipe.low_memory:
        pipe.dit = None
        pipe.upsampler = None
        aggressive_cleanup()
    pipe._load_decoders()
    pipe._decode_and_save_video(video_latent, audio_latent, out_path, frame_rate=args.fps)
    total = time.time() - t0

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
