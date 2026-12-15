#!/usr/bin/env python3
"""Gemma 3 12B bf16 streaming encoder — loads layers one at a time.

Peak memory: ~3 GB (vs ~24 GB for full load).
Uses mx.load lazy to stream weights per layer from disk.
"""
from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

mx.set_cache_limit(0)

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


def _build_layer_index(gemma_path: Path):
    """Build mapping: layer_idx -> [(short_key, shard_path, full_key)]"""
    layer_map = {}
    for sf in sorted(gemma_path.glob("model-*.safetensors")):
        keys = list(mx.load(str(sf), return_metadata=True)[0].keys()) if hasattr(mx.load, '__code__') else []
        # Just get keys from lazy load
        d = mx.load(str(sf))
        for k in d:
            prefix_lm = "language_model.model.layers."
            prefix_m = "model.layers."
            if k.startswith(prefix_lm):
                rest = k[len(prefix_lm):]
                dot = rest.index(".")
                li = int(rest[:dot])
                short = rest[dot+1:]
                layer_map.setdefault(li, []).append((short, sf, k))
            elif k.startswith(prefix_m) and not k.startswith("language_model"):
                rest = k[len(prefix_m):]
                dot = rest.index(".")
                li = int(rest[:dot])
                short = rest[dot+1:]
                layer_map.setdefault(li, []).append((short, sf, k))
        del d
        gc.collect()
    return layer_map


def main():
    EMBED_CACHE.mkdir(parents=True, exist_ok=True)
    prompts = [a for a in sys.argv[1:] if not a.startswith("@@")]
    if not prompts:
        print("[stream-encode] No prompts", flush=True)
        return

    uncached = []
    for p in prompts:
        key = hashlib.sha1(p.encode()).hexdigest()[:12]
        if not (EMBED_CACHE / f"{key}.safetensors").exists():
            uncached.append(p)

    if not uncached:
        print(f"[stream-encode] All {len(prompts)} already cached", flush=True)
        return

    print(f"[stream-encode] {len(uncached)} to encode", flush=True)

    gemma_path = _resolve_gemma_path()
    print(f"[stream-encode] Gemma path: {gemma_path}", flush=True)

    # Load model structure lazily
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

    # Only materialize embed_tokens
    mx.eval(inner.embed_tokens.parameters())
    print(f"[stream-encode] Embed tokens loaded, MLX: {mx.get_active_memory() / 2**30:.1f} GB", flush=True)

    # Build layer index from actual shard contents
    print("[stream-encode] Scanning shards...", flush=True)
    layer_map = _build_layer_index(gemma_path)
    print(f"[stream-encode] Found {len(layer_map)} layers across shards", flush=True)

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

        shared_layer = inner.layers[0]

        for li in range(NUM_LAYERS):
            entries = layer_map.get(li, [])
            if not entries:
                raise ValueError(f"No weights found for layer {li}")

            # Load only the keys we need from each shard
            pairs = []
            shards_needed = set(e[1] for e in entries)
            for sf in shards_needed:
                sd = mx.load(str(sf))
                for short_key, s, full_key in entries:
                    if s == sf:
                        pairs.append((short_key, sd[full_key]))
                del sd

            shared_layer.load_weights(pairs)
            mx.eval(shared_layer.parameters())
            del pairs
            gc.collect()
            mx.clear_cache()

            # Forward
            h = shared_layer(h, mask=combined_mask, cache=None)
            if isinstance(h, tuple):
                h = h[0]
            mx.eval(h)
            all_states.append(h)

            gc.collect()
            mx.clear_cache()

            if li % 12 == 11:
                print(f"  Layer {li+1}/{NUM_LAYERS}, MLX: {mx.get_active_memory() / 2**30:.1f} GB", flush=True)

        gc.collect()
        mx.clear_cache()

        # Run connector
        from ltx_core_mlx.text_encoders.gemma.feature_extractor import GemmaFeaturesExtractorV2
        from ltx_core_mlx.utils.weights import load_split_safetensors

        ext = GemmaFeaturesExtractorV2()
        cw = load_split_safetensors(MODEL_DIR / "connector.safetensors", prefix="connector.")
        ext.connector.load_weights(list(cw.items()))
        mx.eval(ext.parameters())

        video, audio = ext(all_states, attention_mask=attention_mask)
        mx.eval(video, audio)

        del ext, all_states, h, cw
        gc.collect()
        mx.clear_cache()

        out_path = EMBED_CACHE / f"{key}.safetensors"
        mx.save_safetensors(str(out_path), {"video": video, "audio": audio})
        dt = time.time() - t0
        print(f"[stream-encode] ({pi+1}/{len(uncached)}) {key} in {dt:.1f}s", flush=True)
        del video, audio
        gc.collect()
        mx.clear_cache()

    print(f"[stream-encode] Done — {len(uncached)} embeddings cached", flush=True)


if __name__ == "__main__":
    main()
