#!/usr/bin/env python3.11
"""Temporal upsampling for LTX-2.5 videos: doubles frame count (and fps) using the
temporal x2 latent upsampler + 4-step ancestral re-denoise.

Usage:
    python3.11 temporal_upsample.py --work-dir gen/fee_story_portrait/work \
        --prompt-file prompts/p00.txt --out output_48fps.mp4 \
        [--rounds 1] [--split 36]

The input is a work directory of chunk_NNN.safetensors (from generate_long_ltx25.py)
or a single --latent file. Each round doubles frames: 1 round = 2x, 2 rounds = 4x.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")

import mlx.core as mx
import mlx.nn as nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))

from ltx_core_mlx.components.diffusion_steps import EulerAncestralDiffusionStep
from ltx_core_mlx.model.upsampler import LatentUpsampler
from ltx_core_mlx.utils.memory import aggressive_cleanup
from ltx_core_mlx.utils.positions import compute_audio_positions, compute_audio_token_count, compute_video_positions
from ltx_pipelines_mlx.distilled import DistilledPipeline, Stage1Result
import ltx_pipelines_mlx.distilled as distilled_mod
from ltx_pipelines_mlx.scheduler import LTX_2_5_DISTILLED_SIGMAS

TEMPORAL_SCALE = 8
TEMPORAL_SIGMAS = list(LTX_2_5_DISTILLED_SIGMAS[4:])  # 4-step schedule
TEMPORAL_ANCESTRAL_ETA = 0.5
ANCHOR_KEYFRAME_STRENGTH = 0.95


def load_temporal_upsampler(model_dir: Path) -> LatentUpsampler:
    stem = "temporal_upscaler_x2_v1_0"
    weights_path = model_dir / f"{stem}.safetensors"
    config_path = model_dir / f"{stem}_config.json"
    if not weights_path.exists():
        raise FileNotFoundError(f"Temporal upsampler not found: {weights_path}")

    with open(config_path) as f:
        raw = json.load(f)
    config = raw.get("config", raw)
    upsampler = LatentUpsampler.from_config(config)

    from ltx_core_mlx.loader import load_split_safetensors
    raw_w = load_split_safetensors(weights_path)
    prefix = stem + "."
    if raw_w and all(k.startswith(prefix) for k in raw_w):
        raw_w = {k[len(prefix):]: v for k, v in raw_w.items()}
    upsampler.load_weights(list(raw_w.items()))
    print(f"[temporal] Loaded temporal upsampler: {weights_path} ({sum(v.nbytes for v in mx.load(str(weights_path)).values()) / 1e6:.0f} MB)", flush=True)
    return upsampler


def assemble_latents(work_dir: Path) -> tuple[mx.array, mx.array]:
    """Assemble video and audio latents from chunk files."""
    chunks = sorted(work_dir.glob("chunk_*.safetensors"))
    if not chunks:
        raise FileNotFoundError(f"No chunk_*.safetensors in {work_dir}")
    print(f"[temporal] Assembling {len(chunks)} chunks from {work_dir}", flush=True)

    video_parts, audio_parts = [], []
    for i, ck in enumerate(chunks):
        d = mx.load(str(ck))
        v, a = d["video"], d["audio"]
        video_parts.append(v)
        audio_parts.append(a)
        if i == 0:
            print(f"  chunk shape: video {v.shape}, audio {a.shape}", flush=True)

    video = mx.concatenate(video_parts, axis=2)
    audio = mx.concatenate(audio_parts, axis=2)
    mx.eval(video, audio)
    pixel_frames = (video.shape[2] - 1) * TEMPORAL_SCALE + 1
    print(f"[temporal] Assembled: video {video.shape}, audio {audio.shape}, {pixel_frames} pixel frames", flush=True)
    return video, audio


def temporal_upsample_latent(video: mx.array, upsampler: LatentUpsampler) -> mx.array:
    """Apply temporal x2 upsampler: doubles latent frames (minus 1 due to first-frame drop)."""
    t0 = time.time()
    result = upsampler(video)
    mx.eval(result)
    # After temporal x2: F_in latent -> 2*F_in - 1 latent (first frame dropped in upsampler)
    dt = time.time() - t0
    print(f"[temporal] Upsampled: {video.shape} -> {result.shape} in {dt:.1f}s", flush=True)
    return result


def denoise_temporal_tile(
    pipe: DistilledPipeline,
    stage1: Stage1Result,
    tile_video: mx.array,
    *,
    cond_fps: float,
    anchors: list[tuple[int, mx.array]],
    audio_tokens: mx.array,
    noise_seed: int,
    init_seed: int,
    lead_in: mx.array | None = None,
) -> mx.array:
    """Re-denoise one temporal tile with 4-step ancestral Euler."""
    F, H, W = tile_video.shape[2], tile_video.shape[3], tile_video.shape[4]
    tokens, _ = pipe.video_patchifier.patchify(tile_video)
    conditionings = []

    from ltx_core_mlx.conditioning.types.keyframe_cond import VideoConditionByKeyframeIndex
    from ltx_core_mlx.conditioning.types.latent_cond import VideoConditionByLatentIndex

    for local_index, latent in anchors:
        kf_tokens, _ = pipe.video_patchifier.patchify(latent)
        conditionings.append(
            VideoConditionByKeyframeIndex(
                frame_idx=local_index,
                keyframe_latent=kf_tokens,
                spatial_dims=(F, H, W),
                frame_rate=cond_fps,
                strength=ANCHOR_KEYFRAME_STRENGTH,
            )
        )

    if lead_in is not None:
        lead_tokens, _ = pipe.video_patchifier.patchify(lead_in)
        conditionings.append(
            VideoConditionByLatentIndex(
                frame_indices=list(range(lead_in.shape[2])), clean_latent=lead_tokens, strength=1.0
            )
        )

    video_state = distilled_mod.create_noised_state(
        base_shape=tokens.shape,
        conditionings=conditionings,
        spatial_dims=(F, H, W),
        positions=compute_video_positions(F, H, W, frame_rate=cond_fps),
        seed=init_seed,
        sigma=TEMPORAL_SIGMAS[0],
        initial_latent=tokens,
    )
    audio_state = distilled_mod.create_noised_state(
        base_shape=audio_tokens.shape,
        conditionings=[],
        spatial_dims=(F, H, W),
        positions=compute_audio_positions(audio_tokens.shape[1]),
        seed=init_seed + 1,
        sigma=0.0,
        initial_latent=audio_tokens,
        frozen=True,
    )
    output = distilled_mod.euler_ancestral_denoising_loop(
        transformer=distilled_mod.X0Model(pipe.dit),
        video_state=video_state,
        audio_state=audio_state,
        video_text_embeds=stage1.video_embeds,
        audio_text_embeds=stage1.audio_embeds,
        sigmas=TEMPORAL_SIGMAS,
        stepper=EulerAncestralDiffusionStep(eta=TEMPORAL_ANCESTRAL_ETA),
        noise_seed=noise_seed,
    )
    latent = pipe.video_patchifier.unpatchify(output.video_latent[:, :F * H * W, :], (F, H, W))
    mx.eval(latent)
    return latent


def run_temporal_round(
    pipe: DistilledPipeline,
    stage1: Stage1Result,
    video_latent: mx.array,
    audio_latent: mx.array,
    upsampler: LatentUpsampler,
    *,
    canvas_frames: int,
    frame_rate: float,
    seed: int,
    round_idx: int,
    tile_latent_frames: int = 16,
) -> tuple[mx.array, int]:
    """One temporal round: upsample x2 then re-denoise in tiles."""
    video_latent = temporal_upsample_latent(video_latent, upsampler)
    num_frames = 2 * (canvas_frames - 1) + 1
    current_fps = frame_rate * (2 ** round_idx)
    cond_fps = min(60.0, current_fps) if current_fps > 30.0 else current_fps

    F_total = video_latent.shape[2]
    H, W = video_latent.shape[3], video_latent.shape[4]

    # Simple tiling: split into tiles of tile_latent_frames, overlap by 1 frame (keyframe anchor)
    tiles = []
    pos = 0
    while pos < F_total:
        end = min(pos + tile_latent_frames, F_total)
        tiles.append((pos, end))
        if end >= F_total:
            break
        pos = end - 1  # overlap by 1 latent frame (anchor)

    print(f"[temporal] Round {round_idx}: {len(tiles)} tiles, {F_total} latent frames, fps={current_fps}", flush=True)

    # Resample audio for the full upsampled length
    full_audio_tokens = compute_audio_token_count(num_frames, frame_rate=cond_fps)
    # Linearly stretch audio latent to match new frame count
    from ltx_pipelines_mlx.dfr import resample_audio_time
    audio_stretched = resample_audio_time(audio_latent, 0, audio_latent.shape[2], full_audio_tokens)

    pieces = []
    for tile_idx, (start, end) in enumerate(tiles):
        t0 = time.time()
        tile_video = video_latent[:, :, start:end]
        tile_frames = (end - start - 1) * TEMPORAL_SCALE + 1

        # Audio for this tile
        audio_start = int(start / F_total * audio_stretched.shape[2])
        audio_end = min(int(end / F_total * audio_stretched.shape[2]) + 1, audio_stretched.shape[2])
        tile_audio_latent = audio_stretched[:, :, audio_start:audio_end]
        tile_audio_tokens, _ = pipe.audio_patchifier.patchify(tile_audio_latent)

        # Anchors: first and last frame of the tile
        anchors = [(0, video_latent[:, :, start:start + 1])]
        if end < F_total:
            anchors.append(((end - start - 1) * TEMPORAL_SCALE, video_latent[:, :, end - 1:end]))

        # Lead-in from previous tile
        lead_in = None
        if tile_idx > 0 and len(pieces) > 0:
            lead_in = pieces[-1][:, :, -1:]  # last frame of previous tile

        tile_result = denoise_temporal_tile(
            pipe, stage1, tile_video,
            cond_fps=cond_fps,
            anchors=anchors,
            audio_tokens=tile_audio_tokens,
            noise_seed=seed + 1000 * round_idx + tile_idx,
            init_seed=seed + 1000 * round_idx + tile_idx + 500,
            lead_in=lead_in,
        )

        # Strip overlap from non-first tiles
        if tile_idx > 0:
            tile_result = tile_result[:, :, 1:]

        pieces.append(tile_result)
        dt = time.time() - t0
        print(f"  tile {tile_idx}/{len(tiles)}: {start}-{end} ({tile_result.shape[2]} frames) in {dt:.1f}s", flush=True)
        aggressive_cleanup()

    video_latent = mx.concatenate(pieces, axis=2)
    mx.eval(video_latent)
    print(f"[temporal] Round {round_idx} done: {video_latent.shape}, {num_frames} pixel frames", flush=True)
    return video_latent, num_frames


def main():
    ap = argparse.ArgumentParser(description="Temporal upsample LTX-2.5 video latents")
    ap.add_argument("--work-dir", required=True, help="Directory with chunk_NNN.safetensors")
    ap.add_argument("--prompt-file", required=True, help="Prompt text file (for text embeddings)")
    ap.add_argument("--out", required=True, help="Output video path")
    ap.add_argument("--rounds", type=int, default=1, choices=[1, 2], help="Temporal upsample rounds (1=2x, 2=4x)")
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tile-frames", type=int, default=16, help="Latent frames per temporal tile")
    ap.add_argument("--split", type=int, default=0, help="Two-Mac split point (0=disabled, 36=default)")
    ap.add_argument("--lora", action="append", default=[], help="LoRA paths")
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--no-decode", action="store_true", help="Save upsampled latents without decoding")
    a = ap.parse_args()

    MODEL_DIR = Path(os.environ.get("LTX25_MODEL_DIR", "")) if os.environ.get("LTX25_MODEL_DIR") else \
        sorted((Path.home() / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]

    work_dir = Path(a.work_dir).expanduser()

    # Setup two-Mac split if requested
    if a.split > 0:
        import subprocess, tempfile
        SPLIT_DIR = Path.home() / "ltxv-duo/ltx25_split"
        sys.path.insert(0, str(SPLIT_DIR))
        import remote_range

        r = subprocess.run(["ssh", "-G", "drawthings-mac"], capture_output=True, text=True, timeout=5)
        remote_ip = None
        for line in r.stdout.splitlines():
            if line.lower().startswith("hostname"):
                remote_ip = line.split()[1]; break
        r2 = subprocess.run(["route", "-n", "get", remote_ip], capture_output=True, text=True, timeout=5)
        iface = None
        for line in r2.stdout.splitlines():
            if "interface:" in line:
                iface = line.split(":")[1].strip()
        r3 = subprocess.run(["ifconfig", iface], capture_output=True, text=True, timeout=5)
        local_ip = None
        for line in r3.stdout.splitlines():
            if "inet " in line:
                local_ip = line.strip().split()[1]
        print(f"[split] TB: local={local_ip} remote={remote_ip}", flush=True)

        pointer = tempfile.NamedTemporaryFile("w", suffix=".ckpt", delete=False).name
        ckpt = str(MODEL_DIR / "transformer-distilled.safetensors")
        with open(pointer, "w") as f:
            f.write(ckpt)

        fs = subprocess.Popen(
            [sys.executable, "-u", str(SPLIT_DIR / "block_file_server_ltx.py"),
             "--bind", local_ip, "--port", "9851", "--model-pointer", pointer],
            stdout=sys.stderr, stderr=subprocess.STDOUT)
        time.sleep(1.5)

        def on_ckpt(path):
            with open(pointer + ".tmp", "w") as f:
                f.write(path)
            os.replace(pointer + ".tmp", pointer)
        on_ckpt(ckpt)

        remote_range.install(
            split=a.split, last=47, host="drawthings-mac", host2=None,
            file_server_host=local_ip, file_server_port=9851,
            on_ckpt=on_ckpt, disk_only=False)
        print(f"[split] blocks {a.split}-47 on remote", flush=True)

    # Assemble latents
    video_latent, audio_latent = assemble_latents(work_dir)
    canvas_frames = (video_latent.shape[2] - 1) * TEMPORAL_SCALE + 1

    # Load temporal upsampler
    temporal_up = load_temporal_upsampler(MODEL_DIR)

    # Load pipeline (for DiT, text encoder, patchifiers, decoder)
    print("[temporal] Loading pipeline...", flush=True)

    class _TUPipeline(DistilledPipeline):
        _emb = {}
        def _load_text_encoder(self): pass
        def _encode_text(self, p, **kw): return self._emb[p]

    pipe = _TUPipeline(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True)
    if a.lora:
        pipe._pending_loras = [(os.path.expanduser(p), a.lora_strength) for p in a.lora]

    # Encode prompt
    prompt = Path(a.prompt_file).expanduser().read_text().strip()
    print("[temporal] Encoding prompt...", flush=True)
    pipe.prompt_encoder.load()
    video_embeds, audio_embeds = pipe.prompt_encoder.encode(prompt)
    mx.eval(video_embeds, audio_embeds)
    pipe.prompt_encoder.free()
    aggressive_cleanup()
    print(f"[temporal] Embeddings: video {video_embeds.shape}, audio {audio_embeds.shape}", flush=True)

    # Patchify audio for Stage1Result
    audio_tokens, _ = pipe.audio_patchifier.patchify(audio_latent)
    mx.eval(audio_tokens)

    # Create Stage1Result with the required fields
    stage1 = Stage1Result(
        video_tokens=mx.zeros((1, 1, 128)),  # placeholder
        audio_tokens=audio_tokens,
        latent_dims=(video_latent.shape[2], video_latent.shape[3], video_latent.shape[4]),
        video_embeds=video_embeds,
        audio_embeds=audio_embeds,
        generated_keyframes=None,
        x0_model=None,
        nag=None,
        resolved_images=[],
        relay_mask=lambda *a, **kw: None,
        relay_audio_mask=lambda *a, **kw: None,
    )

    # Run temporal rounds
    num_frames = canvas_frames
    for r in range(1, a.rounds + 1):
        print(f"\n[temporal] === Round {r}/{a.rounds} ===", flush=True)
        video_latent, num_frames = run_temporal_round(
            pipe, stage1, video_latent, audio_latent, temporal_up,
            canvas_frames=num_frames,
            frame_rate=a.fps * (2 ** (r - 1)),
            seed=a.seed,
            round_idx=r,
            tile_latent_frames=a.tile_frames,
        )

    # Stretch audio latent to match the upsampled video duration
    final_fps = a.fps * (2 ** a.rounds)
    final_audio_tokens = compute_audio_token_count(num_frames, frame_rate=final_fps)
    from ltx_pipelines_mlx.dfr import resample_audio_time
    audio_out = resample_audio_time(audio_latent, 0, audio_latent.shape[2], final_audio_tokens)
    mx.eval(audio_out)
    print(f"[temporal] Audio stretched: {audio_latent.shape} -> {audio_out.shape}", flush=True)

    if a.no_decode:
        out_latent = Path(a.out).with_suffix(".safetensors")
        mx.save_safetensors(str(out_latent), {"video": video_latent, "audio": audio_out})
        print(f"[temporal] Saved upsampled latents to {out_latent}", flush=True)
        return

    # Patch VAE decode to temporal-only (no spatial tiling)
    from ltx_core_mlx.model.video_vae.video_vae import TilingConfig, TemporalTilingConfig
    import ltx_core_mlx.model.video_vae.video_vae as vae_mod
    def _temporal_only(latent_shape, frame_rate=24.0, budget_bytes=None):
        tc = TemporalTilingConfig(tile_size_in_frames=16, tile_overlap_in_frames=8)
        return TilingConfig(temporal_config=tc)
    vae_mod._compute_decode_tiling = _temporal_only

    # Decode
    print(f"\n[temporal] Decoding {num_frames} frames at {final_fps} fps (temporal-only VAE)...", flush=True)
    pipe._decode_and_save_video(video_latent, audio_out, os.path.expanduser(a.out), frame_rate=final_fps)
    print(f"[temporal] Done: {a.out}", flush=True)


if __name__ == "__main__":
    main()
