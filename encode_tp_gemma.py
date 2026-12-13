#!/usr/bin/env python3
"""Gemma 3 12B bf16 text encoder for LTX-2.3.

Loads Gemma bf16 fully, encodes prompts, caches to ~/.cache/ltx23_embeds/.
Peak memory: ~24 GB (runs as subprocess before TP generation).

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
    """Encode prompts using Gemma bf16 (full load) + connector."""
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
    print(f"[encode] Loading Gemma bf16...", flush=True)
    inner, tokenizer = _create_model_structure(gemma_path)
    mx.eval(inner.parameters())
    print(f"[encode] Gemma loaded, MLX: {mx.get_active_memory() / 2**30:.1f} GB", flush=True)

    T = MAX_LENGTH
    causal = mx.triu(mx.full((T, T), -1e9, dtype=mx.bfloat16), k=1)

    for pi, prompt in enumerate(uncached):
        key = hashlib.sha1(prompt.encode()).hexdigest()[:12]
        t0 = time.time()

        token_ids, attention_mask = _tokenize(tokenizer, prompt)
        mx.eval(token_ids, attention_mask)

        pad = (1 - attention_mask[:, None, None, :].astype(mx.bfloat16)) * -1e9
        combined_mask = causal[None, None, :, :] + pad

        h = inner.embed_tokens(token_ids)
        h = h * mx.array(HIDDEN_DIM**0.5, dtype=mx.bfloat16).astype(h.dtype)
        mx.eval(h)
        all_states = [h]

        for li in range(NUM_LAYERS):
            h = inner.layers[li](h, mask=combined_mask, cache=None)
            if isinstance(h, tuple):
                h = h[0]
            mx.eval(h)
            all_states.append(h)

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

    del inner, tokenizer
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
