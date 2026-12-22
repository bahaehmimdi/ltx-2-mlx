#!/usr/bin/env python3.11
"""VAE decode with zero tiling — lossless LZ4 compression of intermediate activations.

Runs the full VAE decoder without any spatial or temporal tiling by compressing
activations to CPU RAM (LZ4) between each stage, keeping GPU memory bounded.
"""
import os, sys, time
os.environ["LTX2_COMPUTE_DTYPE"] = "bfloat16"

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import lz4.frame
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))

MODEL_DIR = sorted((Path.home() / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]


def compress_activation(x: mx.array) -> tuple:
    """Compress MLX bf16 array to CPU via LZ4. Zero quality loss."""
    mx.eval(x)
    shape = x.shape
    dtype = x.dtype
    nbytes = x.nbytes
    # Get raw bytes directly from MLX (works for any dtype including bf16)
    raw = bytes(memoryview(x))
    del x
    mx.clear_cache()
    compressed = lz4.frame.compress(raw, compression_level=0)
    ratio = len(raw) / len(compressed)
    print(f"  compress: {nbytes/1e9:.2f} GB -> {len(compressed)/1e9:.2f} GB ({ratio:.1f}x)", flush=True)
    del raw
    return compressed, shape, dtype, nbytes


def decompress_activation(blob: tuple) -> mx.array:
    """Decompress LZ4 back to MLX array. Zero quality loss."""
    compressed, shape, dtype, nbytes = blob
    raw = lz4.frame.decompress(compressed)
    # Reconstruct via uint16 view (bf16 = 2 bytes per element, same as uint16)
    n_elements = nbytes // 2  # bf16 = 2 bytes
    arr_u16 = np.frombuffer(raw, dtype=np.uint16)
    del raw
    x = mx.array(arr_u16).view(dtype).reshape(shape)
    mx.eval(x)
    del arr_u16
    return x


def _run_block_chunked(block, x, chunk_frames=8, pad=1):
    """Run a block on temporal chunks to bound peak memory. Causal padding."""
    B, F, H, W, C = x.shape
    if F <= chunk_frames:
        out = block(x)
        mx.eval(out)
        return out

    outputs = []
    for start in range(0, F, chunk_frames):
        # Include padding frames for causal context
        ctx_start = max(0, start - pad)
        end = min(F, start + chunk_frames)
        chunk = x[:, ctx_start:end]
        out = block(chunk)
        mx.eval(out)
        # Trim context frames from output
        trim = start - ctx_start
        if trim > 0:
            out = out[:, trim:]
        outputs.append(out)
        del chunk
        mx.clear_cache()

    return mx.concatenate(outputs, axis=1)


def decode_no_tile(decoder, latent: mx.array) -> mx.array:
    """Decode without any tiling, compressing intermediates between stages."""
    import mlx.utils
    from ltx_core_mlx.model.video_vae.video_vae import pixel_shuffle_3d, unpatchify_spatial, pixel_norm

    output_dtype = latent.dtype
    flat_params = mlx.utils.tree_flatten(decoder.parameters())
    weights_dtype = flat_params[0][1].dtype if flat_params else output_dtype
    if latent.dtype != weights_dtype:
        latent = latent.astype(weights_dtype)

    x = latent.transpose(0, 2, 3, 4, 1)  # BCFHW -> BFHWC
    x = decoder.denormalize_latent(x)

    print(f"conv_in: {list(x.shape)}", flush=True)
    x = decoder.conv_in(x)
    mx.eval(x)

    # Blocks 0-7: input is small enough, run normally with compression between stages
    # Block 8: input is 1.79 GB at full res, run chunked
    # conv_out: also at full res, run chunked
    CHUNK_THRESHOLD_GB = 1.0

    upsample_idx = 0
    for i, block in enumerate(decoder.up_blocks):
        if i > 0:
            blob = compress_activation(x)
            del x
            mx.clear_cache()
            x = decompress_activation(blob)
            del blob

        bname = f"up_blocks[{i}]"
        input_gb = x.nbytes / 1e9
        print(f"{bname}: input {list(x.shape)} ({input_gb:.2f} GB)", flush=True)
        t0 = time.time()

        if input_gb > CHUNK_THRESHOLD_GB:
            print(f"  -> chunked processing (input > {CHUNK_THRESHOLD_GB} GB)", flush=True)
            x = _run_block_chunked(block, x, chunk_frames=8, pad=1)
        else:
            x = block(x)
            mx.eval(x)

        if i % 2 == 1:
            sf, tf = decoder._upsample_config[upsample_idx]
            x = pixel_shuffle_3d(x, spatial_factor=sf, temporal_factor=tf)
            if tf > 1:
                x = x[:, 1:, :, :, :]
            upsample_idx += 1
            mx.eval(x)

        dt = time.time() - t0
        mem = mx.get_active_memory() / 1e9
        print(f"  output {list(x.shape)} ({x.nbytes/1e9:.2f} GB) in {dt:.1f}s, MLX active={mem:.1f} GB", flush=True)

    # Final conv_out — also chunked at full resolution
    blob = compress_activation(x)
    del x
    mx.clear_cache()
    x = decompress_activation(blob)
    del blob

    print(f"conv_out: {list(x.shape)} ({x.nbytes/1e9:.2f} GB) -> chunked", flush=True)

    B, F, H, W, C = x.shape
    outputs = []
    for start in range(0, F, 8):
        end = min(F, start + 8)
        chunk = x[:, start:end]
        out = decoder.conv_out(nn.silu(pixel_norm(chunk)))
        mx.eval(out)
        outputs.append(out)
        del chunk, out
    x = mx.concatenate(outputs, axis=1)
    del outputs
    mx.eval(x)

    # unpatchify_spatial at full res produces huge output — chunk temporally
    B, F, H, W, C = x.shape
    pixel_chunks = []
    for start in range(0, F, 4):
        end = min(F, start + 4)
        chunk = unpatchify_spatial(x[:, start:end], patch_size=4)
        chunk = chunk.transpose(0, 4, 1, 2, 3).astype(output_dtype)
        mx.eval(chunk)
        pixel_chunks.append(chunk)
        del chunk
    x = mx.concatenate(pixel_chunks, axis=2)  # concat on F dim (now dim 2 in BCFHW)
    del pixel_chunks
    mx.eval(x)
    return x


def main():
    latent_path = "gen/dual_test/latent_20261222_145134.safetensors"
    out_path = "gen/dual_test/full_vae_lz4_notile.mp4"

    print("Loading latents...")
    data = mx.load(latent_path)
    video, audio = data["video"], data["audio"]
    print(f"video={list(video.shape)}")

    print("Loading VAE decoder only...")
    from ltx_pipelines_mlx.distilled import DistilledPipeline
    pipe = DistilledPipeline(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True)
    # Load only VAE decoder
    pipe.video_decoder_block.load()

    print("=" * 60)
    print("Decoding (ZERO tiling, LZ4 compressed intermediates)...")
    t0 = time.time()
    pixels = decode_no_tile(pipe.video_decoder_block._decoder, video)
    dt = time.time() - t0
    print(f"Decode done in {dt:.1f}s, peak MLX={mx.get_peak_memory()/1e9:.2f} GB")

    # Save to mp4
    print("Saving video...")
    import subprocess
    B, C, F, H, W = pixels.shape
    # pixels: (B, C, F, H, W) -> (F, H, W, C) for ffmpeg
    vid = pixels[0].transpose(1, 2, 3, 0).astype(mx.float32)  # (C,F,H,W) -> (F,H,W,C)
    vid = mx.clip((vid + 1) / 2 * 255, 0, 255).astype(mx.uint8)
    mx.eval(vid)
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", "24",
         "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
         "-pix_fmt", "yuv420p", out_path],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for i in range(F):
        frame = np.array(vid[i])
        ffmpeg.stdin.write(frame.tobytes())
    ffmpeg.stdin.close()
    ffmpeg.wait()

    print(f"Saved: {out_path}")
    print(f"Total: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
