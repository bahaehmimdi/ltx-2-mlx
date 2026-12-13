#!/usr/bin/env python3
"""Block-streaming Gemma 3 12B bf16 text encoder for LTX-2.3.

Loads each Gemma layer one at a time from SSD, computes, frees.
Peak memory: ~3 GB (1 layer + accumulated states + connector).
Encodes multiple prompts in one run.

Usage:
  python3.11 encode_tp_gemma.py "prompt one" "prompt two" ...

Called automatically by generate_tp_ltx.py when embeddings aren't cached.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))

EMBED_CACHE = Path.home() / ".cache" / "ltx23_embeds"
MODEL_DIR = ROOT / "models" / "pinkcherry-ltx23-ssd"
GEMMA_BF16 = "mlx-community/gemma-3-12b-it-bf16"
NUM_LAYERS = 48
MAX_LENGTH = 1024
HIDDEN_DIM = 3840


def _resolve_gemma_path() -> Path:
    from huggingface_hub import scan_cache_dir
    for repo in scan_cache_dir().repos:
        if repo.repo_id == GEMMA_BF16:
            for rev in repo.revisions:
                return Path(rev.snapshot_path)
    raise FileNotFoundError(f"{GEMMA_BF16} not in HF cache")


def _tokenize(tokenizer, text: str):
    encoded = tokenizer.encode(text)
    if len(encoded) > MAX_LENGTH:
        encoded = encoded[:MAX_LENGTH]
    pad_len = MAX_LENGTH - len(encoded)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ids = [pad_id] * pad_len + encoded
    mask = [0] * pad_len + [1] * len(encoded)
    return (mx.array([ids], dtype=mx.int32),
            mx.array([mask], dtype=mx.int32))


def _build_index(gemma_path: Path):
    """Map each layer number to its safetensors file + key list."""
    idx = json.loads((gemma_path / "model.safetensors.index.json").read_text())

    layer_files: dict[int, dict[str, str]] = {}
    embed_info: dict[str, str] = {}
    norm_info: dict[str, str] = {}

    strip = ["language_model.model.", "language_model.", "model."]

    for key, fname in idx["weight_map"].items():
        clean = key
        for pfx in strip:
            if clean.startswith(pfx):
                clean = clean[len(pfx):]
                break

        if "layers." in clean:
            n = int(clean.split("layers.")[1].split(".")[0])
            if n not in layer_files:
                layer_files[n] = {}
            layer_files[n][clean] = fname
        elif "embed_tokens" in clean:
            embed_info[clean] = fname
        elif clean == "norm.weight":
            norm_info[clean] = fname

    return layer_files, embed_info, norm_info


def _load_weights_for(gemma_path: Path, key_to_file: dict[str, str]) -> dict[str, mx.array]:
    """Load specific weights from safetensors files."""
    files_needed: dict[str, list[str]] = {}
    for key, fname in key_to_file.items():
        files_needed.setdefault(fname, []).append(key)

    strip = ["language_model.model.", "language_model.", "model."]
    out = {}
    for fname, keys in files_needed.items():
        raw_keys = set()
        clean_map = {}
        for ck in keys:
            for pfx in strip:
                rk = pfx + ck
                raw_keys.add(rk)
                clean_map[rk] = ck

            raw_keys.add(ck)
            clean_map[ck] = ck

        all_w = mx.load(str(gemma_path / fname))
        for rk, v in all_w.items():
            if rk in clean_map:
                out[clean_map[rk]] = v
            elif rk in raw_keys:
                out[rk] = v
    return out


def _create_model_structure(gemma_path: Path):
    """Create Gemma model structure (empty) + tokenizer."""
    cfg_path = gemma_path / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        if cfg.get("model_type", "") == "gemma4_unified":
            cfg["model_type"] = "gemma4"
            cfg_path.write_text(json.dumps(cfg, indent=2))

    _orig = nn.Module.load_weights
    nn.Module.load_weights = lambda self_, w, **kw: _orig(self_, w, strict=False)
    try:
        from mlx_lm import load as mlx_lm_load
        model, tokenizer = mlx_lm_load(str(gemma_path), lazy=True)
    finally:
        nn.Module.load_weights = _orig

    inner = model
    for attr in ("model", "language_model", "model"):
        if hasattr(inner, attr):
            inner = getattr(inner, attr)
        if hasattr(inner, "embed_tokens"):
            break

    return inner, tokenizer


def _run_connector(all_states, attention_mask):
    from ltx_core_mlx.text_encoders.gemma.feature_extractor import GemmaFeaturesExtractorV2
    from ltx_core_mlx.utils.weights import load_split_safetensors

    ext = GemmaFeaturesExtractorV2()
    cw = load_split_safetensors(MODEL_DIR / "connector.safetensors", prefix="connector.")
    ext.connector.load_weights(list(cw.items()))
    mx.eval(ext.parameters())

    v, a = ext(all_states, attention_mask=attention_mask)
    mx.eval(v, a)

    del ext
    mx.clear_cache()
    return v, a


def encode_prompts(prompts: list[str]):
    """Encode prompts using block-streamed Gemma bf16 + connector."""
    EMBED_CACHE.mkdir(parents=True, exist_ok=True)

    uncached = []
    for p in prompts:
        key = hashlib.sha1(p.encode()).hexdigest()[:12]
        if not (EMBED_CACHE / f"{key}.safetensors").exists():
            uncached.append(p)

    if not uncached:
        print(f"[encode] All {len(prompts)} prompts already cached", flush=True)
        return

    print(f"[encode] {len(uncached)} to encode, {len(prompts) - len(uncached)} cached", flush=True)

    gemma_path = _resolve_gemma_path()
    layer_index, embed_info, norm_info = _build_index(gemma_path)

    print(f"[encode] Creating model structure...", flush=True)
    inner, tokenizer = _create_model_structure(gemma_path)

    # Load embedding weights (kept for all prompts, ~2 GB)
    embed_w = _load_weights_for(gemma_path, embed_info)
    inner.load_weights(list(embed_w.items()), strict=False)
    mx.eval(inner.embed_tokens.parameters())
    del embed_w
    mx.clear_cache()
    print(f"[encode] Embeddings loaded, MLX: {mx.get_active_memory() / 2**30:.1f} GB", flush=True)

    T = MAX_LENGTH
    causal = mx.triu(mx.full((T, T), -1e9, dtype=mx.bfloat16), k=1)

    for pi, prompt in enumerate(uncached):
        key = hashlib.sha1(prompt.encode()).hexdigest()[:12]
        t0 = time.time()

        token_ids, attention_mask = _tokenize(tokenizer, prompt)
        mx.eval(token_ids, attention_mask)

        pad = (1 - attention_mask[:, None, None, :].astype(mx.bfloat16)) * -1e9
        combined_mask = causal[None, None, :, :] + pad

        # Embedding
        h = inner.embed_tokens(token_ids)
        h = h * mx.array(HIDDEN_DIM**0.5, dtype=mx.bfloat16).astype(h.dtype)
        mx.eval(h)
        all_states = [h]

        # Block-stream: load each layer, compute, free
        for li in range(NUM_LAYERS):
            layer_w = _load_weights_for(gemma_path, layer_index[li])
            inner.layers[li].load_weights(list(layer_w.items()), strict=False)
            mx.eval(inner.layers[li].parameters())
            del layer_w

            h = inner.layers[li](h, mask=combined_mask, cache=None)
            if isinstance(h, tuple):
                h = h[0]
            mx.eval(h)
            all_states.append(h)

            # Free this layer's weights by replacing with tiny placeholders
            flat = nn.utils.tree_flatten(inner.layers[li].parameters())
            inner.layers[li].load_weights(
                [(k, mx.zeros((1,), dtype=mx.bfloat16)) for k, _ in flat],
                strict=False,
            )
            mx.clear_cache()

        # Connector
        video, audio = _run_connector(all_states, attention_mask)
        del all_states, h
        mx.clear_cache()

        out_path = EMBED_CACHE / f"{key}.safetensors"
        mx.save_safetensors(str(out_path), {"video": video, "audio": audio})
        dt = time.time() - t0
        print(f"[encode] ({pi+1}/{len(uncached)}) {key} in {dt:.1f}s — "
              f"MLX: {mx.get_active_memory() / 2**30:.1f} GB", flush=True)
        del video, audio
        mx.clear_cache()

    print(f"[encode] Done — {len(uncached)} embeddings cached", flush=True)


def main():
    prompts = [a for a in sys.argv[1:] if not a.startswith("@@")]
    if not prompts:
        print("[encode] No prompts", flush=True)
        return
    encode_prompts(prompts)


if __name__ == "__main__":
    main()
