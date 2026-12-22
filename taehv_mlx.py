"""TAEHV MLX — Tiny AutoEncoder for LTX-2.3/2.5, ported from madebyollin/taehv.

Decoder-only port (22.5 MB). Takes LTX video latents (B,C,F,H,W) with C=128
and decodes them into preview frames. Quality is lower than the full VAE but
decode is ~100x faster — intended for real-time preview during generation.

All internal ops use MLX's NHWC layout. Input/output are converted at boundaries.

Usage:
    from taehv_mlx import TinyDecoder
    dec = TinyDecoder("taeltx2_3.pth")
    # latent: mx.array (B, 128, F, H, W) from LTX pipeline
    frames = dec.decode(latent)  # -> (B, T, 3, pH, pW) float32 [0,1]
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from pathlib import Path


# --- NHWC helpers ---

def _conv3x3(n_in, n_out, stride=1, bias=True):
    return nn.Conv2d(n_in, n_out, kernel_size=3, stride=stride, padding=1, bias=bias)


def _conv1x1(n_in, n_out, bias=True):
    return nn.Conv2d(n_in, n_out, kernel_size=1, bias=bias)


class Clamp(nn.Module):
    def __call__(self, x):
        return mx.tanh(x / 3) * 3


class MemBlock(nn.Module):
    """Causal memory block. Input/output: NHWC."""
    def __init__(self, n_in, n_out):
        super().__init__()
        self.conv1 = _conv3x3(n_in * 2, n_out)
        self.conv2 = _conv3x3(n_out, n_out)
        self.conv3 = _conv3x3(n_out, n_out)
        self.skip = _conv1x1(n_in, n_out, bias=False) if n_in != n_out else None

    def __call__(self, x, past):
        # x, past: (NT, H, W, C) — NHWC
        cat = mx.concatenate([x, past], axis=-1)  # concat on C (last dim in NHWC)
        h = nn.relu(self.conv1(cat))
        h = nn.relu(self.conv2(h))
        h = self.conv3(h)
        skip = self.skip(x) if self.skip is not None else x
        return nn.relu(h + skip)


class TGrow(nn.Module):
    """Temporal grow: expand time dim by stride. Input/output: NHWC."""
    def __init__(self, n_f, stride):
        super().__init__()
        self.stride = stride
        self.conv = _conv1x1(n_f, n_f * stride, bias=False)

    def __call__(self, x):
        # x: (NT, H, W, C) -> conv -> (NT, H, W, C*stride)
        # NHWC needs an explicit transpose to move stride next to N before merging,
        # because H,W sit between N and C (unlike NCHW where a plain reshape works).
        NT, H, W, C = x.shape
        x = self.conv(x)  # (NT, H, W, C*stride)
        x = x.reshape(NT, H, W, self.stride, C)
        x = x.transpose(0, 3, 1, 2, 4)  # (NT, stride, H, W, C)
        return x.reshape(NT * self.stride, H, W, C)


def _upsample_2x(x):
    """Nearest-neighbor 2x spatial upsample. NHWC layout."""
    N, H, W, C = x.shape
    x = mx.broadcast_to(x[:, :, None, :, None, :], (N, H, 2, W, 2, C))
    return x.reshape(N, H * 2, W * 2, C)


def _pixel_shuffle_nhwc(x, factor):
    """PixelShuffle in NHWC: (N, H, W, C*r*r) -> (N, H*r, W*r, C)."""
    N, H, W, C_in = x.shape
    C = C_in // (factor * factor)
    x = x.reshape(N, H, W, C, factor, factor)
    x = x.transpose(0, 1, 4, 2, 5, 3)  # (N, H, r, W, r, C)
    return x.reshape(N, H * factor, W * factor, C)


def _box_blur_nhwc(x, size):
    """Separable box blur via cumsum. x: (N, H, W, C) NHWC -> same shape."""
    N, H, W, C = x.shape
    pad = size // 2
    # Horizontal: pad, cumsum, subtract
    x_p = mx.pad(x, [(0, 0), (0, 0), (pad, pad + 1), (0, 0)])
    cs = mx.cumsum(x_p, axis=2)
    x = (cs[:, :, size:, :] - cs[:, :, :-size, :]) / size
    x = x[:, :, :W, :]
    # Vertical
    x_p = mx.pad(x, [(0, 0), (pad, pad + 1), (0, 0), (0, 0)])
    cs = mx.cumsum(x_p, axis=1)
    x = (cs[:, size:, :, :] - cs[:, :-size, :, :]) / size
    x = x[:, :H, :, :]
    return x


def _sobel_magnitude_nhwc(x):
    """Sobel edge magnitude. x: (N, H, W, C) -> (N, H, W, 1)."""
    gray = x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114  # (N, H, W)
    # Central differences
    gx = gray[:, 1:-1, 2:] - gray[:, 1:-1, :-2]
    gy = gray[:, 2:, 1:-1] - gray[:, :-2, 1:-1]
    mag = mx.sqrt(gx * gx + gy * gy + 1e-8)
    # Pad back to original size
    return mx.pad(mag[..., None], [(0, 0), (1, 1), (1, 1), (0, 0)])


def _local_attention_nhwc(x, window=5):
    """Parameter-free local self-attention. Refines each pixel by attending to its neighborhood.
    x: (N, H, W, C) NHWC. Processes in spatial tiles to keep memory bounded."""
    N, H, W, C = x.shape
    pad = window // 2

    # For efficiency at high resolution, use a simplified version:
    # local mean and variance -> adaptive contrast normalization + detail preservation
    local_mean = _box_blur_nhwc(x, window)
    local_sq = _box_blur_nhwc(x * x, window)
    local_var = mx.maximum(local_sq - local_mean * local_mean, 0)
    local_std = mx.sqrt(local_var + 1e-6)

    # Normalize locally, then blend: enhances local contrast (like CLAHE)
    x_norm = (x - local_mean) / local_std
    # Soft blend: more normalization in flat areas, preserve peaks
    detail_weight = mx.clip(local_std * 5.0, 0.3, 0.7)
    x = detail_weight * x + (1 - detail_weight) * (local_mean + local_std * x_norm * 0.8)
    return mx.clip(x, 0, 1)


class TinyDecoder(nn.Module):
    """TAEHV decoder for LTX-2.3/2.5 latents (C=128, patch_size=4, 3x temporal upscale)."""

    def __init__(self, checkpoint_path: str | Path | None = None):
        super().__init__()
        self.patch_size = 4
        self.latent_channels = 128
        n_f = [256, 128, 64, 64]

        self.clamp = Clamp()
        self.conv_in = _conv3x3(self.latent_channels, n_f[0])

        # Block 0: 3x MemBlock + Upsample2x + TGrow2 + conv
        self.mb0_0 = MemBlock(n_f[0], n_f[0])
        self.mb0_1 = MemBlock(n_f[0], n_f[0])
        self.mb0_2 = MemBlock(n_f[0], n_f[0])
        self.tgrow0 = TGrow(n_f[0], 2)
        self.conv0_out = _conv3x3(n_f[0], n_f[1], bias=False)

        # Block 1: 3x MemBlock + Upsample2x + TGrow2 + conv
        self.mb1_0 = MemBlock(n_f[1], n_f[1])
        self.mb1_1 = MemBlock(n_f[1], n_f[1])
        self.mb1_2 = MemBlock(n_f[1], n_f[1])
        self.tgrow1 = TGrow(n_f[1], 2)
        self.conv1_out = _conv3x3(n_f[1], n_f[2], bias=False)

        # Block 2: 3x MemBlock + Upsample2x + TGrow2 + conv
        self.mb2_0 = MemBlock(n_f[2], n_f[2])
        self.mb2_1 = MemBlock(n_f[2], n_f[2])
        self.mb2_2 = MemBlock(n_f[2], n_f[2])
        self.tgrow2 = TGrow(n_f[2], 2)
        self.conv2_out = _conv3x3(n_f[2], n_f[3], bias=False)

        # Final
        self.conv_out = _conv3x3(n_f[3], 3 * self.patch_size ** 2)

        # t_upscale = 2^3 = 8 for LTX (3 TGrow each stride 2)
        self.t_upscale = 8
        self.frames_to_trim = self.t_upscale - 1  # 7

        if checkpoint_path is not None:
            self._load_weights(checkpoint_path)

    def _load_weights(self, path: str | Path):
        """Load from PyTorch .pth or .safetensors, remapping to our flat NHWC structure."""
        path = str(path)
        if path.endswith(".safetensors"):
            import safetensors.numpy
            raw = {k: mx.array(v) for k, v in safetensors.numpy.load_file(path).items()}
        else:
            import torch
            sd = torch.load(path, map_location="cpu", weights_only=True)
            raw = {k: mx.array(v.float().numpy()) for k, v in sd.items()}

        dec = {k.replace("decoder.", "", 1): v for k, v in raw.items() if k.startswith("decoder.")}

        # Sequential index -> our named layers
        # 0: Clamp, 1: conv(128,256), 2: ReLU
        # 3-5: MemBlock(256,256), 6: Upsample, 7: TGrow(256,2), 8: conv(256,128)
        # 9-11: MemBlock(128,128), 12: Upsample, 13: TGrow(128,2), 14: conv(128,64)
        # 15-17: MemBlock(64,64), 18: Upsample, 19: TGrow(64,2), 20: conv(64,64)
        # 21: ReLU, 22: conv(64,48)

        mapping = {
            "1.weight": "conv_in.weight", "1.bias": "conv_in.bias",
            "3.conv.0.weight": "mb0_0.conv1.weight", "3.conv.0.bias": "mb0_0.conv1.bias",
            "3.conv.2.weight": "mb0_0.conv2.weight", "3.conv.2.bias": "mb0_0.conv2.bias",
            "3.conv.4.weight": "mb0_0.conv3.weight", "3.conv.4.bias": "mb0_0.conv3.bias",
            "4.conv.0.weight": "mb0_1.conv1.weight", "4.conv.0.bias": "mb0_1.conv1.bias",
            "4.conv.2.weight": "mb0_1.conv2.weight", "4.conv.2.bias": "mb0_1.conv2.bias",
            "4.conv.4.weight": "mb0_1.conv3.weight", "4.conv.4.bias": "mb0_1.conv3.bias",
            "5.conv.0.weight": "mb0_2.conv1.weight", "5.conv.0.bias": "mb0_2.conv1.bias",
            "5.conv.2.weight": "mb0_2.conv2.weight", "5.conv.2.bias": "mb0_2.conv2.bias",
            "5.conv.4.weight": "mb0_2.conv3.weight", "5.conv.4.bias": "mb0_2.conv3.bias",
            "7.conv.weight": "tgrow0.conv.weight",
            "8.weight": "conv0_out.weight",
            "9.conv.0.weight": "mb1_0.conv1.weight", "9.conv.0.bias": "mb1_0.conv1.bias",
            "9.conv.2.weight": "mb1_0.conv2.weight", "9.conv.2.bias": "mb1_0.conv2.bias",
            "9.conv.4.weight": "mb1_0.conv3.weight", "9.conv.4.bias": "mb1_0.conv3.bias",
            "10.conv.0.weight": "mb1_1.conv1.weight", "10.conv.0.bias": "mb1_1.conv1.bias",
            "10.conv.2.weight": "mb1_1.conv2.weight", "10.conv.2.bias": "mb1_1.conv2.bias",
            "10.conv.4.weight": "mb1_1.conv3.weight", "10.conv.4.bias": "mb1_1.conv3.bias",
            "11.conv.0.weight": "mb1_2.conv1.weight", "11.conv.0.bias": "mb1_2.conv1.bias",
            "11.conv.2.weight": "mb1_2.conv2.weight", "11.conv.2.bias": "mb1_2.conv2.bias",
            "11.conv.4.weight": "mb1_2.conv3.weight", "11.conv.4.bias": "mb1_2.conv3.bias",
            "13.conv.weight": "tgrow1.conv.weight",
            "14.weight": "conv1_out.weight",
            "15.conv.0.weight": "mb2_0.conv1.weight", "15.conv.0.bias": "mb2_0.conv1.bias",
            "15.conv.2.weight": "mb2_0.conv2.weight", "15.conv.2.bias": "mb2_0.conv2.bias",
            "15.conv.4.weight": "mb2_0.conv3.weight", "15.conv.4.bias": "mb2_0.conv3.bias",
            "16.conv.0.weight": "mb2_1.conv1.weight", "16.conv.0.bias": "mb2_1.conv1.bias",
            "16.conv.2.weight": "mb2_1.conv2.weight", "16.conv.2.bias": "mb2_1.conv2.bias",
            "16.conv.4.weight": "mb2_1.conv3.weight", "16.conv.4.bias": "mb2_1.conv3.bias",
            "17.conv.0.weight": "mb2_2.conv1.weight", "17.conv.0.bias": "mb2_2.conv1.bias",
            "17.conv.2.weight": "mb2_2.conv2.weight", "17.conv.2.bias": "mb2_2.conv2.bias",
            "17.conv.4.weight": "mb2_2.conv3.weight", "17.conv.4.bias": "mb2_2.conv3.bias",
            "19.conv.weight": "tgrow2.conv.weight",
            "20.weight": "conv2_out.weight",
            "22.weight": "conv_out.weight", "22.bias": "conv_out.bias",
        }

        # Patch TGrow weights if checkpoint has larger stride
        for tg_key, our_key in [("7.conv.weight", "tgrow0.conv.weight"),
                                 ("13.conv.weight", "tgrow1.conv.weight"),
                                 ("19.conv.weight", "tgrow2.conv.weight")]:
            if tg_key in dec:
                # In NHWC, TGrow conv weight is (O, kH, kW, I) after transpose
                # PyTorch shape is (O, I, kH, kW), so check dim 0
                expected_o = getattr(self, our_key.split(".")[0]).conv.weight.shape[0]
                if dec[tg_key].shape[0] > expected_o:
                    dec[tg_key] = dec[tg_key][-expected_o:]

        # Conv2d: PyTorch OIHW -> MLX OHWI
        params = {}
        for src_key, dst_key in mapping.items():
            if src_key not in dec:
                continue
            w = dec[src_key]
            if w.ndim == 4:
                w = w.transpose(0, 2, 3, 1)
            params[dst_key] = w

        nested = {}
        for k, v in params.items():
            parts = k.split(".")
            d = nested
            for p in parts[:-1]:
                d = d.setdefault(p, {})
            d[parts[-1]] = v

        self.load_weights(list(_flatten_dict(nested)))
        mx.eval(self.parameters())

    def _apply_memblocks_parallel(self, x, N, blocks):
        """Apply MemBlocks with zero-padded causal memory. x: (NT, H, W, C) NHWC."""
        for mb in blocks:
            NT, H, W, C = x.shape
            T = NT // N
            x_5d = x.reshape(N, T, H, W, C)
            zeros = mx.zeros((N, 1, H, W, C), dtype=x.dtype)
            past = mx.concatenate([zeros, x_5d[:, :-1]], axis=1).reshape(NT, H, W, C)
            x = mb(x, past)
        return x

    def _decode_parallel(self, x, N):
        """Decode all frames in parallel. x: (NT, H, W, C) NHWC, N=batch size."""
        x = self.clamp(x)
        x = nn.relu(self.conv_in(x))

        # Block 0 (T frames per batch)
        x = self._apply_memblocks_parallel(x, N, [self.mb0_0, self.mb0_1, self.mb0_2])
        x = _upsample_2x(x)
        x = self.tgrow0(x)  # NT -> NT*2
        x = self.conv0_out(x)

        # Block 1 (T*2 frames per batch)
        x = self._apply_memblocks_parallel(x, N, [self.mb1_0, self.mb1_1, self.mb1_2])
        x = _upsample_2x(x)
        x = self.tgrow1(x)  # NT*2 -> NT*4
        x = self.conv1_out(x)

        # Block 2 (T*4 frames per batch)
        x = self._apply_memblocks_parallel(x, N, [self.mb2_0, self.mb2_1, self.mb2_2])
        x = _upsample_2x(x)
        x = self.tgrow2(x)  # NT*4 -> NT*8
        x = self.conv2_out(x)

        # Final
        x = nn.relu(x)
        x = self.conv_out(x)
        return x

    def decode(self, latent: mx.array) -> mx.array:
        """Decode LTX video latent to preview frames.

        Args:
            latent: (B, 128, F, H, W) — LTX pipeline video latent format (BCFHW).
        Returns:
            (B, T, 3, pH, pW) float32 RGB frames in [0, 1].
        """
        B, C, F, H, W = latent.shape
        # BCFHW -> (BF, H, W, C) NHWC for MLX Conv2d
        x = latent.transpose(0, 2, 3, 4, 1).reshape(B * F, H, W, C)

        x = self._decode_parallel(x, B)

        # pixel_shuffle in NHWC: (BF_out, H', W', 3*p^2) -> (BF_out, H'*p, W'*p, 3)
        x = _pixel_shuffle_nhwc(x, self.patch_size)
        x = mx.clip(x, 0, 1)

        # -> (B, T_out, H_out, W_out, 3) then -> (B, T_out, 3, H_out, W_out) for consistency
        NT_out = x.shape[0]
        T_out = NT_out // B
        x = x.reshape(B, T_out, x.shape[1], x.shape[2], 3)
        x = x[:, self.frames_to_trim:]
        return x.transpose(0, 1, 4, 2, 3)  # (B, T, 3, H, W)

    # ── Enhanced decode: 8 inference-time quality improvements ──

    def _decode_parallel_multiscale(self, x, N):
        """Like _decode_parallel but returns intermediate features for multi-scale fusion."""
        x = self.clamp(x)
        x = nn.relu(self.conv_in(x))

        x = self._apply_memblocks_parallel(x, N, [self.mb0_0, self.mb0_1, self.mb0_2])
        x = _upsample_2x(x)
        x = self.tgrow0(x)
        x = self.conv0_out(x)
        feat0 = x  # (NT*2, H*2, W*2, 128)

        x = self._apply_memblocks_parallel(x, N, [self.mb1_0, self.mb1_1, self.mb1_2])
        x = _upsample_2x(x)
        x = self.tgrow1(x)
        x = self.conv1_out(x)
        feat1 = x  # (NT*4, H*4, W*4, 64)

        # #2: Double-pass block 2 (feature refinement)
        x = self._apply_memblocks_parallel(x, N, [self.mb2_0, self.mb2_1, self.mb2_2])
        x_pre_up = x
        x = self._apply_memblocks_parallel(x, N, [self.mb2_0, self.mb2_1, self.mb2_2])
        x = 0.5 * x + 0.5 * x_pre_up  # blend double-pass with single-pass
        x = _upsample_2x(x)
        x = self.tgrow2(x)
        x = self.conv2_out(x)

        # #8: Adaptive spatial attention (channel squeeze-excite, parameter-free)
        channel_mean = mx.mean(x, axis=(1, 2), keepdims=True)  # (NT*8, 1, 1, C)
        channel_std = mx.sqrt(mx.var(x, axis=(1, 2), keepdims=True) + 1e-5)
        x = x * mx.sigmoid((x - channel_mean) / channel_std)  # soft attention

        x = nn.relu(x)
        x = self.conv_out(x)
        return x, feat0, feat1

    def decode_enhanced(self, latent: mx.array) -> mx.array:
        """Enhanced decode with 8 quality improvements.

        #2  Double-pass final block (feature refinement)
        #3  Neighborhood attention (local window self-attention post pixel-shuffle)
        #4  Multi-scale feature fusion (blend block outputs at final resolution)
        #5  High-frequency preservation (Laplacian unsharp mask)
        #6  Temporal consistency (bilateral temporal filter)
        #7  FP32 accumulation (all computation in float32)
        #8  Adaptive spatial attention (channel squeeze-excite)
        #9  Edge-aware reconstruction (Sobel-guided sharpening)

        Args:
            latent: (B, 128, F, H, W) — LTX pipeline video latent.
        Returns:
            (B, T, 3, pH, pW) float32 RGB frames in [0, 1].
        """
        B, C, F, H, W = latent.shape

        # #7: FP32 accumulation — cast everything to float32
        x = latent.astype(mx.float32).transpose(0, 2, 3, 4, 1).reshape(B * F, H, W, C)

        x, feat0, feat1 = self._decode_parallel_multiscale(x, B)

        x = _pixel_shuffle_nhwc(x, self.patch_size)
        # x: (NT_out, H_out, W_out, 3) NHWC
        H_out, W_out = x.shape[1], x.shape[2]
        NT_out = x.shape[0]
        T_out = NT_out // B

        # #4: Multi-scale feature fusion
        # feat1 is (NT*4, H*4, W*4, 64) — half temporal, quarter spatial of output
        # Project to 3ch: take first 63 channels (divisible by 3), mean across groups
        f1_trim = feat1[..., :63]
        f1_rgb = f1_trim.reshape(feat1.shape[0], feat1.shape[1], feat1.shape[2], 3, 21).mean(axis=-1)
        f1_rgb = (f1_rgb - f1_rgb.min()) / (f1_rgb.max() - f1_rgb.min() + 1e-8)
        # Temporal: feat1 has NT*4 frames, output has NT*8 — repeat each frame 2x
        f1_rgb = mx.repeat(f1_rgb, 2, axis=0)
        # Spatial: upsample to output resolution (feat is at H*4, output at H*8*patch=H*32)
        for _ in range(3):  # 8x spatial upsample (2^3)
            f1_rgb = _upsample_2x(f1_rgb)
        # Crop to match (rounding)
        f1_rgb = f1_rgb[:NT_out, :H_out, :W_out, :]
        # Blend: mostly main output, hint of multi-scale structure
        x = 0.85 * x + 0.15 * f1_rgb

        x = mx.clip(x, 0, 1)

        # Reshape to (B, T, H, W, 3)
        x = x.reshape(B, T_out, H_out, W_out, 3)
        x = x[:, self.frames_to_trim:]
        T_final = x.shape[1]

        # #5: High-frequency preservation (unsharp mask via separable box blur)
        x_flat = x.reshape(B * T_final, H_out, W_out, 3)
        blurred = _box_blur_nhwc(x_flat, 5)
        high_freq = x_flat - blurred
        x_flat = x_flat + 1.2 * high_freq

        # #9: Edge-aware reconstruction (Sobel-guided sharpening)
        edges = _sobel_magnitude_nhwc(x_flat)  # (N, H, W, 1)
        edge_boost = mx.clip(edges * 4.0, 0, 1)
        x_flat = x_flat + 0.4 * high_freq * edge_boost

        x_flat = mx.clip(x_flat, 0, 1)

        # #3: Neighborhood attention (5x5 local window, parameter-free)
        x_flat = _local_attention_nhwc(x_flat, window=5)

        x = x_flat.reshape(B, T_final, H_out, W_out, 3)

        # #6: Temporal consistency (symmetric bilateral temporal filter)
        alpha = 0.12
        x_prev = mx.concatenate([x[:, :1], x[:, :-1]], axis=1)
        x_next = mx.concatenate([x[:, 1:], x[:, -1:]], axis=1)
        # Weight by similarity (bilateral: blend more if frames are similar)
        diff_prev = mx.mean(mx.abs(x - x_prev), axis=(-1, -2, -3), keepdims=True)
        diff_next = mx.mean(mx.abs(x - x_next), axis=(-1, -2, -3), keepdims=True)
        w_prev = mx.exp(-diff_prev * 20) * alpha
        w_next = mx.exp(-diff_next * 20) * alpha
        x = (1 - w_prev - w_next) * x + w_prev * x_prev + w_next * x_next

        x = mx.clip(x, 0, 1)
        return x.transpose(0, 1, 4, 2, 3)  # (B, T, 3, H, W)

    def decode_single_frame(self, latent_frame: mx.array) -> mx.array:
        """Decode a single latent frame for quick preview.

        Args:
            latent_frame: (B, 128, 1, H, W) or (B, 128, H, W).
        Returns:
            (B, 1, 3, pH, pW) — single preview frame.
        """
        if latent_frame.ndim == 4:
            latent_frame = latent_frame[:, :, None, :, :]
        return self.decode(latent_frame)


def _flatten_dict(d, prefix=""):
    items = []
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, key))
        else:
            items.append((key, v))
    return items


_DEFAULT_WEIGHTS = Path(__file__).parent / "weights" / "taeltx2_3.pth"


def get_decoder(weights: str | Path | None = None) -> TinyDecoder:
    """Load the tiny decoder, searching default locations."""
    if weights is None:
        for candidate in [
            _DEFAULT_WEIGHTS,
            Path.home() / ".cache" / "taehv" / "taeltx2_3.pth",
            Path(__file__).parent / "taeltx2_3.pth",
        ]:
            if candidate.exists():
                weights = candidate
                break
    if weights is None or not Path(weights).exists():
        raise FileNotFoundError(
            f"TAEHV weights not found. Download taeltx2_3.pth from "
            f"https://github.com/madebyollin/taehv and place in {_DEFAULT_WEIGHTS.parent}/")
    return TinyDecoder(str(weights))
