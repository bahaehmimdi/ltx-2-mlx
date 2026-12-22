"""LTX-2.3 AV Transformer — tensor parallel over both Macs (~/mlx-tp/tp.py).

Block-streaming TP: each of the 48 BasicAVTransformerBlocks is loaded from SSD
one at a time (block streaming) with weights pre-sharded per rank (Megatron
tensor parallelism). Both Macs compute every block simultaneously; tp.all_sum
after each attention/FFN output joins the partial results.

    # 1. Prepare shards (run once per checkpoint+LoRA combination)
    python3 tp_ltx23.py --prepare --lora ~/Documents/mila_ltx23_lora.safetensors:1.0

    # 2. Generate (via run_tp.sh on rank 0)
    ~/mlx-tp/run_tp.sh ltx-2-mlx/generate_tp_ltx.py @@prompt "..." @@out video.mp4
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, str(Path.home() / "mlx-tp"))
import tp  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))

from ltx_core_mlx.model.transformer.attention import Attention  # noqa: E402
from ltx_core_mlx.model.transformer.feed_forward import FeedForward  # noqa: E402
from ltx_core_mlx.model.transformer.transformer import BasicAVTransformerBlock  # noqa: E402

sys.path.insert(0, str(ROOT / "api_server"))
from tb_detect import resolve_peer
HOST = resolve_peer()
RANK1_DIR = "ltx23-tp"
RANK0_DIR = Path.home() / ".cache" / "ltx23_tp"
MODEL_DIR = ROOT / "models" / "pinkcherry-ltx23-ssd"
NUM_BLOCKS = 48

_SD_REMAP = [
    (".to_out.0.", ".to_out."),
    (".ff.net.0.proj.", ".ff.proj_in."),
    (".ff.net.2.", ".ff.proj_out."),
    (".audio_ff.net.0.proj.", ".audio_ff.proj_in."),
    (".audio_ff.net.2.", ".audio_ff.proj_out."),
    ("timestep_embedder.linear_1.", "timestep_embedder.linear1."),
    ("timestep_embedder.linear_2.", "timestep_embedder.linear2."),
]

_ATTN_NAMES = ("attn1", "attn2", "audio_attn1", "audio_attn2",
               "audio_to_video_attn", "video_to_audio_attn")
_FF_NAMES = ("ff", "audio_ff")

_HEAD_INFO = {
    "attn1": (32, 128), "attn2": (32, 128),
    "audio_attn1": (32, 64), "audio_attn2": (32, 64),
    "audio_to_video_attn": (32, 64), "video_to_audio_attn": (32, 64),
}

_BLOCK_PAT = re.compile(
    r"(?:model\.diffusion_model\.)?(?:transformer\.)?transformer_blocks\.(\d+)\."
)


def _remap_key(k: str) -> str:
    for old, new in _SD_REMAP:
        k = k.replace(old, new)
    return k


def _extract_block(all_w: dict, idx: int) -> list[tuple[str, mx.array]]:
    pat = re.compile(
        rf"(?:model\.diffusion_model\.)?(?:transformer\.)?transformer_blocks\.{idx}\."
    )
    return [(k[pat.match(k).end():], v) for k, v in all_w.items() if pat.match(k)]


def _extract_non_block(all_w: dict) -> dict[str, mx.array]:
    return {k: v for k, v in all_w.items() if not _BLOCK_PAT.match(k)}


def _head_range(full_heads: int, head_dim: int, rank: int) -> tuple[int, int]:
    s0, s1 = tp.split_sizes(full_heads * head_dim, tp.FRAC0, head_dim)
    local_heads = [s0 // head_dim, s1 // head_dim]
    start = 0 if rank == 0 else local_heads[0]
    return start, local_heads[rank]


# ---- Weight sharding ----

def shard_block_weights(
    weights: list[tuple[str, mx.array]], rank: int
) -> list[tuple[str, mx.array]]:
    out = []
    for k, v in weights:
        attn_mod = next((n for n in _ATTN_NAMES if k.startswith(n + ".")), None)
        ff_mod = next((n for n in _FF_NAMES if k.startswith(n + ".")), None)

        if attn_mod:
            _, hd = _HEAD_INFO[attn_mod]
            if k.endswith((".to_q.weight", ".to_q.bias", ".to_k.weight", ".to_k.bias",
                           ".to_v.weight", ".to_v.bias")):
                out.append((k, tp.rows_p(v, rank, unit=hd)))
            elif k.endswith((".to_gate_logits.weight", ".to_gate_logits.bias")):
                out.append((k, tp.rows_p(v, rank, unit=1)))
            elif k.endswith((".q_norm.weight", ".k_norm.weight")):
                out.append((k, tp.rows_p(v, rank, unit=hd)))
            elif k.endswith(".to_out.weight"):
                out.append((k, tp.cols_p(v, rank, unit=hd)))
            elif k.endswith(".to_out.bias"):
                out.append((k, v if rank == 0 else mx.zeros_like(v)))
            else:
                out.append((k, v))
        elif ff_mod:
            if k.endswith((".proj_in.weight", ".proj_in.bias")):
                out.append((k, tp.rows_p(v, rank, unit=1)))
            elif k.endswith(".proj_out.weight"):
                out.append((k, tp.cols_p(v, rank, unit=1)))
            elif k.endswith(".proj_out.bias"):
                out.append((k, v if rank == 0 else mx.zeros_like(v)))
            else:
                out.append((k, v))
        else:
            out.append((k, v))
    return out


# ---- TP Attention ----

class TPAttention(Attention):
    _rope_start: int = 0
    _full_inner_dim: int = 4096

    def _per_head_rms_norm(self, x, norm):
        """Per-head RMSNorm via fused kernel: normalize each head over head_dim only."""
        B, N, _ = x.shape
        flat = x.reshape(B * N * self.num_heads, self.head_dim)
        normed = mx.fast.rms_norm(flat, weight=None, eps=norm.eps)
        w = norm.weight.reshape(self.num_heads, self.head_dim)
        return (normed.reshape(B, N, self.num_heads, self.head_dim) * w).reshape(B, N, -1)

    def __call__(self, x, encoder_hidden_states=None, rope_freqs=None,
                 rope_freqs_k=None, attention_mask=None, perturbation_mask=None):
        B, N, _ = x.shape
        kv_input = encoder_hidden_states if encoder_hidden_states is not None else x

        q = self._per_head_rms_norm(self.to_q(x), self.q_norm)
        k = self._per_head_rms_norm(self.to_k(kv_input), self.k_norm)
        v = self.to_v(kv_input)

        q = q.reshape(B, -1, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, -1, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, -1, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        if self.use_rope and rope_freqs is not None:
            from ltx_core_mlx.model.transformer.rope import apply_rope_split, apply_rope_interleaved
            cos_f, sin_f, rtype = rope_freqs
            s, e = self._rope_start, self._rope_start + self.num_heads
            cos_f, sin_f = cos_f[:, s:e], sin_f[:, s:e]
            _apply = apply_rope_split if rtype == "split" else apply_rope_interleaved
            q = _apply(q, cos_f, sin_f)

            if rope_freqs_k is not None:
                cos_fk, sin_fk, _ = rope_freqs_k
                k = _apply(k, cos_fk[:, s:e], sin_fk[:, s:e])
            elif encoder_hidden_states is None:
                k = _apply(k, cos_f, sin_f)

        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=attention_mask)

        if perturbation_mask is not None:
            out = out * perturbation_mask + v * (1.0 - perturbation_mask)

        if self.to_gate_logits is not None:
            gate = 2.0 * mx.sigmoid(self.to_gate_logits(x))
            out = out * gate.transpose(0, 2, 1)[:, :, :, None]

        out = out.transpose(0, 2, 1, 3).reshape(B, -1, self.num_heads * self.head_dim)
        return self.to_out(out)


# ---- TP Block ----

_VERIFY_BLOCKS = int(os.environ.get("TP_VERIFY", "0"))

class TPBasicAVTransformerBlock(BasicAVTransformerBlock):
    def __call__(self, video_hidden, audio_hidden,
                 video_adaln_params, audio_adaln_params,
                 video_prompt_adaln_params, audio_prompt_adaln_params,
                 av_ca_video_params, av_ca_audio_params,
                 av_ca_a2v_gate_params, av_ca_v2a_gate_params,
                 video_text_embeds=None, audio_text_embeds=None,
                 video_rope_freqs=None, audio_rope_freqs=None,
                 video_cross_rope_freqs=None, audio_cross_rope_freqs=None,
                 video_attention_mask=None, audio_attention_mask=None,
                 video_cross_attention_mask=None, audio_cross_attention_mask=None,
                 perturbations=None, block_idx=0, nag=None):
        from ltx_core_mlx.guidance.perturbations import PerturbationType
        vdim, adim = video_hidden.shape[-1], audio_hidden.shape[-1]

        v_shift_sa, v_scale_sa, v_gate_sa, v_shift_ff, v_scale_ff, v_gate_ff, \
            v_shift_ca, v_scale_ca, v_gate_ca = \
            self._unpack_adaln(video_adaln_params, self.scale_shift_table, 9, vdim)
        a_shift_sa, a_scale_sa, a_gate_sa, a_shift_ff, a_scale_ff, a_gate_ff, \
            a_shift_ca, a_scale_ca, a_gate_ca = \
            self._unpack_adaln(audio_adaln_params, self.audio_scale_shift_table, 9, adim)

        av_v_scale_a2v, av_v_shift_a2v, av_v_scale_v2a, av_v_shift_v2a = \
            self._unpack_adaln(av_ca_video_params, self.scale_shift_table_a2v_ca_video, 4, vdim)
        if av_ca_a2v_gate_params.ndim == 2:
            av_v_gate_a2v = (av_ca_a2v_gate_params + self.scale_shift_table_a2v_ca_video[4, :])[:, None, :]
        else:
            av_v_gate_a2v = av_ca_a2v_gate_params + self.scale_shift_table_a2v_ca_video[None, None, 4, :]
        av_a_scale_a2v, av_a_shift_a2v, av_a_scale_v2a, av_a_shift_v2a = \
            self._unpack_adaln(av_ca_audio_params, self.scale_shift_table_a2v_ca_audio, 4, adim)
        if av_ca_v2a_gate_params.ndim == 2:
            av_a_gate_v2a = (av_ca_v2a_gate_params + self.scale_shift_table_a2v_ca_audio[4, :])[:, None, :]
        else:
            av_a_gate_v2a = av_ca_v2a_gate_params + self.scale_shift_table_a2v_ca_audio[None, None, 4, :]

        # 1. Video self-attention
        video_normed = self._rms_norm(video_hidden) * (1.0 + v_scale_sa) + v_shift_sa
        v_ptb = None
        if perturbations is not None and perturbations.any_in_batch(PerturbationType.SKIP_VIDEO_SELF_ATTN, block_idx):
            v_ptb = perturbations.mask_like(PerturbationType.SKIP_VIDEO_SELF_ATTN, block_idx, video_hidden[:, :1, :1, None])
        video_hidden = video_hidden + tp.all_sum(self.attn1(
            video_normed, rope_freqs=video_rope_freqs,
            attention_mask=video_attention_mask, perturbation_mask=v_ptb)) * v_gate_sa

        # 2. Audio self-attention
        audio_normed = self._rms_norm(audio_hidden) * (1.0 + a_scale_sa) + a_shift_sa
        a_ptb = None
        if perturbations is not None and perturbations.any_in_batch(PerturbationType.SKIP_AUDIO_SELF_ATTN, block_idx):
            a_ptb = perturbations.mask_like(PerturbationType.SKIP_AUDIO_SELF_ATTN, block_idx, audio_hidden[:, :1, :1, None])
        audio_hidden = audio_hidden + tp.all_sum(self.audio_attn1(
            audio_normed, rope_freqs=audio_rope_freqs,
            attention_mask=audio_attention_mask, perturbation_mask=a_ptb)) * a_gate_sa

        # 3. Video text cross-attention
        if video_text_embeds is not None:
            video_normed = self._rms_norm(video_hidden) * (1.0 + v_scale_ca) + v_shift_ca
            vp_shift, vp_scale = self._unpack_adaln(
                video_prompt_adaln_params, self.prompt_scale_shift_table, 2, vdim)
            text_v = video_text_embeds * (1.0 + vp_scale) + vp_shift
            video_hidden = video_hidden + tp.all_sum(self.attn2(
                video_normed, encoder_hidden_states=text_v,
                attention_mask=video_cross_attention_mask)) * v_gate_ca

        # 4. Audio text cross-attention
        if audio_text_embeds is not None:
            audio_normed = self._rms_norm(audio_hidden) * (1.0 + a_scale_ca) + a_shift_ca
            ap_shift, ap_scale = self._unpack_adaln(
                audio_prompt_adaln_params, self.audio_prompt_scale_shift_table, 2, adim)
            text_a = audio_text_embeds * (1.0 + ap_scale) + ap_shift
            audio_hidden = audio_hidden + tp.all_sum(self.audio_attn2(
                audio_normed, encoder_hidden_states=text_a,
                attention_mask=audio_cross_attention_mask)) * a_gate_ca

        # 5-6. AV cross-modal attention
        video_norm3 = self._rms_norm(video_hidden)
        audio_norm3 = self._rms_norm(audio_hidden)

        video_q_a2v = video_norm3 * (1.0 + av_v_scale_a2v) + av_v_shift_a2v
        audio_kv_a2v = audio_norm3 * (1.0 + av_a_scale_a2v) + av_a_shift_a2v
        a2v_out = tp.all_sum(self.audio_to_video_attn(
            video_q_a2v, encoder_hidden_states=audio_kv_a2v,
            rope_freqs=video_cross_rope_freqs, rope_freqs_k=audio_cross_rope_freqs
        )) * av_v_gate_a2v
        if perturbations is not None and perturbations.any_in_batch(PerturbationType.SKIP_A2V_CROSS_ATTN, block_idx):
            a2v_out = a2v_out * perturbations.mask_like(PerturbationType.SKIP_A2V_CROSS_ATTN, block_idx, video_hidden)
        video_hidden = video_hidden + a2v_out

        audio_q_v2a = audio_norm3 * (1.0 + av_a_scale_v2a) + av_a_shift_v2a
        video_kv_v2a = video_norm3 * (1.0 + av_v_scale_v2a) + av_v_shift_v2a
        v2a_out = tp.all_sum(self.video_to_audio_attn(
            audio_q_v2a, encoder_hidden_states=video_kv_v2a,
            rope_freqs=audio_cross_rope_freqs, rope_freqs_k=video_cross_rope_freqs
        )) * av_a_gate_v2a
        if perturbations is not None and perturbations.any_in_batch(PerturbationType.SKIP_V2A_CROSS_ATTN, block_idx):
            v2a_out = v2a_out * perturbations.mask_like(PerturbationType.SKIP_V2A_CROSS_ATTN, block_idx, audio_hidden)
        audio_hidden = audio_hidden + v2a_out

        # 7. Video FFN
        video_normed = self._rms_norm(video_hidden) * (1.0 + v_scale_ff) + v_shift_ff
        video_hidden = video_hidden + tp.all_sum(self.ff(video_normed)) * v_gate_ff

        # 8. Audio FFN
        audio_normed = self._rms_norm(audio_hidden) * (1.0 + a_scale_ff) + a_shift_ff
        audio_hidden = audio_hidden + tp.all_sum(self.audio_ff(audio_normed)) * a_gate_ff

        return video_hidden, audio_hidden


# ---- TP Block Provider ----

def make_tp_block_provider(shard_dir: Path, rank: int, config):
    shared = BasicAVTransformerBlock(
        video_dim=config.video_dim, audio_dim=config.audio_dim,
        video_num_heads=config.video_num_heads, audio_num_heads=config.audio_num_heads,
        video_head_dim=config.video_head_dim, audio_head_dim=config.audio_head_dim,
        av_cross_num_heads=config.av_cross_num_heads, av_cross_head_dim=config.av_cross_head_dim,
        ff_mult=config.ff_mult, norm_eps=config.norm_eps, ff_bias=config.ff_bias,
    )
    shared.__class__ = TPBasicAVTransformerBlock
    for name in _ATTN_NAMES:
        attn = getattr(shared, name)
        attn.__class__ = TPAttention
        full_h, hd = _HEAD_INFO[name]
        start, _ = _head_range(full_h, hd, rank)
        attn._rope_start = start
        attn._full_inner_dim = full_h * hd

    def provider(idx: int) -> nn.Module:
        path = shard_dir / f"block_{idx:02d}.safetensors"
        w = mx.load(str(path))
        shared.load_weights(list(w.items()), strict=False)
        for n in _ATTN_NAMES:
            a = getattr(shared, n)
            _, hd = _HEAD_INFO[n]
            a.num_heads = a.to_q.weight.shape[0] // hd
        mx.eval(shared.parameters())
        gc.collect()
        return shared

    return provider


# ---- TP Model Wrapper ----

_ARRAY_KWARGS = [
    "video_latent", "audio_latent", "timestep",
    "video_text_embeds", "audio_text_embeds",
    "video_positions", "audio_positions",
    "video_attention_mask", "audio_attention_mask",
    "video_cross_attention_mask", "audio_cross_attention_mask",
    "video_timesteps", "audio_timesteps",
    "video_keyframes_mask",
]


def pack_model_inputs(kwargs):
    meta = {}
    arrays = []
    for name in _ARRAY_KWARGS:
        v = kwargs.get(name)
        if v is not None:
            meta[name] = len(arrays)
            arrays.append(v)
    return meta, arrays


def unpack_model_inputs(meta, arrays):
    kwargs = {}
    for name, idx in meta.items():
        kwargs[name] = arrays[idx]
    return kwargs


class TPModelWrapper(nn.Module):
    """Drop-in wrapper for LTXModel that sends inputs to rank 1 and uses TP block provider.

    After stop_tp() + replace_inner(new_model), __call__ forwards directly to
    the new model (no TP send, no TP block_provider), so x0_model references
    that still point here transparently switch to the clean model.
    """

    def __init__(self, model, block_provider):
        super().__init__()
        self.inner = model
        object.__setattr__(self, "_tp_bp", block_provider)
        object.__setattr__(self, "_lora_sources", [])
        object.__setattr__(self, "_tp_stopped", False)

    def __call__(self, *args, **kwargs):
        if object.__getattribute__(self, "_tp_stopped"):
            return self.inner(*args, **kwargs)
        if tp.rank() == 0:
            meta, arrays = pack_model_inputs(kwargs)
            tp.send("step", meta, arrays)
        kwargs["block_provider"] = object.__getattribute__(self, "_tp_bp")
        return self.inner(*args, **kwargs)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("inner"), name)

    def stop_tp(self):
        if not object.__getattribute__(self, "_tp_stopped"):
            object.__setattr__(self, "_tp_stopped", True)
            tp.stop()

    def replace_inner(self, new_model):
        """Swap the underlying model (used after TP stop to switch to clean streaming)."""
        self.inner = new_model


# ---- Prepare ----

def _tag(ckpt: Path, loras, frac0: float) -> str:
    h = hashlib.sha1(f"{ckpt.name}|{frac0}".encode())
    for p, s in loras:
        h.update(f"|{Path(p).name}|{s}".encode())
    return h.hexdigest()[:12]


def _merge_lora_block(block_w: list, lora_path: str, block_idx: int,
                      scale: float) -> list:
    lw = mx.load(lora_path)
    prefix = f"diffusion_model.transformer_blocks.{block_idx}."
    mods = {}
    for k, v in lw.items():
        if prefix not in k:
            continue
        base = k.split(prefix, 1)[-1]
        for tag, slot in ((".lora_A.weight", "A"), (".lora_B.weight", "B"), (".alpha", "alpha")):
            if base.endswith(tag):
                mods.setdefault(_remap_key(base[:-len(tag)]), {})[slot] = v
    del lw

    out = []
    for k, v in block_w:
        mod_key = k.replace(".weight", "")
        d = mods.get(mod_key)
        if d and "A" in d and "B" in d:
            a, b = d["A"].astype(mx.float32), d["B"].astype(mx.float32)
            s = scale * (float(d["alpha"].item()) / a.shape[0] if "alpha" in d else 1.0)
            v = (v.astype(mx.float32) + s * (b @ a)).astype(v.dtype)
        out.append((k, v))
    return out


def prepare(ckpt_path: Path, loras=(), frac0: float | None = None):
    if frac0 is not None:
        tp.FRAC0 = frac0
    tag = _tag(ckpt_path, loras, tp.FRAC0)

    r0_dir = RANK0_DIR / tag
    r1_remote = f"~/{RANK1_DIR}/{tag}"

    r0_done = (r0_dir / "block_47.safetensors").exists()
    r1_done = subprocess.run(
        tp.ssh_cmd(HOST, f"test -f {r1_remote}/block_47.safetensors && echo y"),
        capture_output=True, text=True).stdout.strip() == "y"

    if r0_done and r1_done:
        print(f"[tp] Shards ready (tag={tag})", flush=True)
        return tag

    print(f"[tp] Loading checkpoint...", flush=True)
    all_w = {_remap_key(k): v for k, v in mx.load(str(ckpt_path)).items()}

    r0_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(tp.ssh_cmd(HOST, f"mkdir -p {r1_remote}"), check=True)
    tmp = RANK0_DIR / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    for idx in range(NUM_BLOCKS):
        block_w = _extract_block(all_w, idx)
        for path, scale in loras:
            block_w = _merge_lora_block(block_w, path, idx, scale)

        if not r0_done:
            mx.save_safetensors(str(r0_dir / f"block_{idx:02d}.safetensors"),
                                dict(shard_block_weights(block_w, 0)))
        if not r1_done:
            tmp_path = tmp / f"block_{idx:02d}.safetensors"
            mx.save_safetensors(str(tmp_path), dict(shard_block_weights(block_w, 1)))
            subprocess.run(tp.rsync_cmd(str(tmp_path),
                           f"{RANK1_DIR}/{tag}/block_{idx:02d}.safetensors"),
                           check=True, capture_output=True)
            tmp_path.unlink()

        del block_w
        gc.collect()
        mx.clear_cache()
        if (idx + 1) % 12 == 0:
            print(f"  sharded blocks 0-{idx}", flush=True)

    non_block = _extract_non_block(all_w)
    del all_w

    if not r0_done:
        mx.save_safetensors(str(r0_dir / "non_block.safetensors"), non_block)
    if not r1_done:
        tmp_nb = tmp / "non_block.safetensors"
        mx.save_safetensors(str(tmp_nb), non_block)
        subprocess.run(tp.rsync_cmd(str(tmp_nb), f"{RANK1_DIR}/{tag}/non_block.safetensors"),
                       check=True, capture_output=True)
        tmp_nb.unlink()
    del non_block
    gc.collect()

    print(f"[tp] Shards ready (tag={tag})", flush=True)
    return tag


# ---- Model construction ----

def build_tp_model(shard_dir: Path, rank: int, config=None):
    from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig
    import dataclasses

    if config is None:
        config = LTXModelConfig.from_checkpoint_dir(MODEL_DIR)

    # 1 physical block to save RAM; restore num_layers for block_provider loop
    model = LTXModel(dataclasses.replace(config, num_layers=1))
    model.config = config

    nb = mx.load(str(shard_dir / "non_block.safetensors"))
    remapped = {}
    for k, v in nb.items():
        clean = _remap_key(k)
        for pfx in ("model.diffusion_model.", "transformer."):
            if clean.startswith(pfx):
                clean = clean[len(pfx):]
                break
        remapped[clean] = v
    model.load_weights(list(remapped.items()), strict=False)
    del nb, remapped
    mx.eval(model.parameters())

    bp = make_tp_block_provider(shard_dir, rank, config)
    return TPModelWrapper(model, bp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--ckpt", default=str(MODEL_DIR / "transformer-distilled-1.1.safetensors"))
    ap.add_argument("--lora", action="append", default=[])
    ap.add_argument("--frac", type=float, default=None)
    a = ap.parse_args()

    loras = []
    for s in a.lora:
        if ":" in s and s.rsplit(":", 1)[-1].replace(".", "", 1).isdigit():
            p, sc = s.rsplit(":", 1)
        else:
            p, sc = s, "1.0"
        loras.append((str(Path(p).expanduser()), float(sc)))

    if a.prepare:
        print(prepare(Path(a.ckpt).expanduser(), loras, a.frac))
