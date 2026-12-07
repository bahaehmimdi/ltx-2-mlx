"""Weight loading utilities for pre-converted MLX safetensors."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


def load_split_safetensors(
    path: str | Path,
    prefix: str | None = None,
) -> dict[str, mx.array]:
    """Load weights from a safetensors file, optionally stripping a prefix.

    Auto-detects PyTorch/Lightricks key format and remaps to MLX format.
    """
    path = Path(path)
    raw = mx.load(str(path))

    if is_pytorch_format(raw):
        raw = remap_pytorch_weights(raw)

    if not prefix:
        return raw

    weights: dict[str, mx.array] = {}
    for key, tensor in raw.items():
        if key.startswith(prefix):
            weights[key[len(prefix) :]] = tensor

    return weights


def _detect_quantization_bits(
    weights: dict[str, mx.array],
    group_size: int = 64,
) -> int:
    """Auto-detect quantization bit width from weight shapes.

    For a quantized Linear(I, O):
      - scales shape: (O, I / group_size)
      - weight shape: (O, I * bits / 32)
    So bits = weight_cols * 32 / (scales_cols * group_size).

    Args:
        weights: Weight dict containing .weight and .scales keys.
        group_size: Quantization group size.

    Returns:
        Detected bit width (typically 4 or 8).
    """
    for key in weights:
        if key.endswith(".scales"):
            weight_key = key.rsplit(".scales", 1)[0] + ".weight"
            if weight_key in weights:
                weight_cols = weights[weight_key].shape[-1]
                scales_cols = weights[key].shape[-1]
                bits = round(weight_cols * 32 / (scales_cols * group_size))
                return bits
    return 8  # default fallback


def apply_quantization(
    model: nn.Module,
    weights: dict[str, mx.array],
    group_size: int = 64,
    bits: int | None = None,
) -> None:
    """Apply quantization to Linear layers that have quantized weights.

    Detects quantized layers by checking for 'scales' and 'biases' keys
    in the weight dict and calls nn.quantize on matching layers.
    Bit width is auto-detected from weight shapes if not specified.

    Args:
        model: The nn.Module to quantize.
        weights: Weight dict (may contain scales/biases for quantized layers).
        group_size: Quantization group size.
        bits: Quantization bit width. Auto-detected if None.
    """
    quantized_layers: set[str] = set()

    for key in weights:
        if key.endswith(".scales"):
            layer_name = key.rsplit(".scales", 1)[0]
            quantized_layers.add(layer_name)

    if not quantized_layers:
        return

    if bits is None:
        bits = _detect_quantization_bits(weights, group_size)

    # Build class predicate: only quantize layers that have scales in the weights
    def _should_quantize(path: str, _module: nn.Module) -> bool:
        return path in quantized_layers and isinstance(_module, nn.Linear)

    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=_should_quantize)


def _remap_pytorch_key(key: str) -> str:
    """Remap a single PyTorch/Lightricks key to MLX format.

    Applies the same transforms as mlx-forge at load time so raw
    Lightricks checkpoints can be loaded without disk conversion.
    """
    if key.startswith("model.diffusion_model."):
        key = "transformer." + key[len("model.diffusion_model."):]
    # ff.net.0.proj -> ff.proj_in  (dot before ff ensures no audio_ff match)
    key = key.replace(".ff.net.0.proj.", ".ff.proj_in.")
    key = key.replace(".ff.net.2.", ".ff.proj_out.")
    # audio_ff uses underscore, needs explicit pattern
    key = key.replace("audio_ff.net.0.proj.", "audio_ff.proj_in.")
    key = key.replace("audio_ff.net.2.", "audio_ff.proj_out.")
    # to_out.0 -> to_out for transformer attention (connector keeps .0.)
    if "embeddings_connector" not in key:
        key = key.replace(".to_out.0.", ".to_out.")
    # linear_1 -> linear1, linear_2 -> linear2 (timestep embedder MLPs)
    key = key.replace("timestep_embedder.linear_1.", "timestep_embedder.linear1.")
    key = key.replace("timestep_embedder.linear_2.", "timestep_embedder.linear2.")
    return key


def is_pytorch_format(raw: dict[str, mx.array]) -> bool:
    """Detect if a safetensors file has PyTorch/Lightricks key format."""
    for key in raw:
        if key.startswith("model.diffusion_model."):
            return True
        break
    return False


def remap_pytorch_weights(raw: dict[str, mx.array]) -> dict[str, mx.array]:
    """Remap all keys from PyTorch/Lightricks to MLX format."""
    return {_remap_pytorch_key(k): v for k, v in raw.items()}


def remap_audio_vae_keys(weights: dict[str, mx.array]) -> dict[str, mx.array]:
    """Remap underscore-prefixed per-channel stats keys for audio VAE.

    MLX treats ``_``-prefixed attributes as private, so safetensors keys
    ``_mean_of_means`` / ``_std_of_means`` must be loaded as
    ``mean_of_means`` / ``std_of_means``.
    """
    return {
        k.replace("._mean_of_means", ".mean_of_means").replace("._std_of_means", ".std_of_means"): v
        for k, v in weights.items()
    }
