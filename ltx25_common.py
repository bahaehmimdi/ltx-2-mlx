"""LTX-2.5 prompt encoding on a 32 GB Mac: the pack's Gemma 4 (26 GB bf16) runs one layer at a time."""
import mlx.core as mx
from transformers import AutoTokenizer

from ltx_core_mlx.text_encoders.gemma import gemma4
from ltx_core_mlx.text_encoders.gemma.encoders.gemma4_encoder import Gemma4TextEncoder

# the pack's tokenizer_config was written by transformers 5 (extra_special_tokens is a list); 4.x needs a dict
Gemma4TextEncoder.load_tokenizer = lambda self, d: setattr(
    self, "_tokenizer", AutoTokenizer.from_pretrained(str(d), extra_special_tokens={})
)


def _streaming_forward(self, input_ids, attention_mask=None):
    """Gemma4TextModel.__call__, but each layer is evaluated then released (the tower is single use)."""
    batch, seq_len = input_ids.shape
    h = self.embed_tokens(input_ids)
    h = h * mx.array(self.embed_scale, dtype=h.dtype)
    pos = mx.broadcast_to(mx.arange(seq_len)[None, :], (batch, seq_len))
    rope = {t: self._rotary_by_type[t](pos) for t in sorted(set(self.config.layer_types))}
    masks = {
        gemma4._FULL_ATTENTION: gemma4.build_attention_mask(seq_len, sliding_window=None, padding_mask=attention_mask, dtype=h.dtype),
        gemma4._SLIDING_ATTENTION: gemma4.build_attention_mask(
            seq_len, sliding_window=self.config.sliding_window, padding_mask=attention_mask, dtype=h.dtype
        ),
    }
    mx.eval(h)
    states = [h]
    for i in range(len(self.layers)):
        t = self.config.layer_types[i]
        h = self.layers[i](h, *rope[t], masks[t])
        mx.eval(h)
        self.layers[i] = None
        mx.clear_cache()
        states.append(h)
    return states


gemma4.Gemma4TextModel.__call__ = _streaming_forward


def pre_encode(pipe, prompts):
    """Fill pipe._emb with every prompt's (video, audio) embeddings; the encoder is reloaded per prompt."""
    for p in prompts:
        if p in pipe._emb:
            continue
        pipe.prompt_encoder.load()
        pipe._emb[p] = pipe.prompt_encoder.encode(p)
        mx.eval(*pipe._emb[p])
        pipe.prompt_encoder.free()
        mx.clear_cache()


def pre_encode_cached(pipe, prompts, path):
    """pre_encode, with the embeddings kept in one safetensors file: a Mac without the 24 GB text encoder loads them instead
    (computed once on the Mac that has it)."""
    import hashlib
    import os

    key = lambda p: hashlib.sha1(p.encode()).hexdigest()[:16]  # noqa: E731
    path = os.path.expanduser(path)
    if os.path.exists(path):
        d = mx.load(path)
        for p in prompts:
            if f"{key(p)}.v" in d:
                pipe._emb[p] = (d[f"{key(p)}.v"], d[f"{key(p)}.a"])
    todo = [p for p in prompts if p not in pipe._emb]
    if todo:
        pre_encode(pipe, todo)
        out = {}
        for p in prompts:
            out[f"{key(p)}.v"], out[f"{key(p)}.a"] = pipe._emb[p]
        mx.save_safetensors(path, out)
