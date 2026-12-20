"""MLP (feed-forward) blocks.

Ported from ltx-core/src/ltx_core/model/transformer/feed_forward.py

Weight keys (relative to parent ``ff`` or ``audio_ff``):
    ``proj_in.{weight,bias}``  -- input projection with GELU (tanh approx)
    ``proj_out.{weight,bias}`` -- output projection

The ``.bias`` keys are present only when the layer was constructed with
``bias=True`` (LTX-2.3 default). LTX-2.5 packs set ``ff_bias=False`` /
``audio_ff_bias=False`` in ``embedded_config.json``, in which case
``proj_in``/``proj_out`` have no bias tensors at all — see
``LTXModelConfig.ff_bias`` / ``audio_ff_bias``.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


class FeedForward(nn.Module):
    """Feed-forward network with GELU (tanh approx) activation.

    Architecture: Linear -> GELU_approx -> Linear

    Weight keys: ``proj_in.{weight,bias}``, ``proj_out.{weight,bias}``
    """

    def __init__(self, dim: int, dim_out: int | None = None, mult: float = 4.0, bias: bool = True):
        super().__init__()
        dim_out = dim_out or dim
        inner_dim = int(dim * mult)
        self.proj_in = nn.Linear(dim, inner_dim, bias=bias)
        self.proj_out = nn.Linear(inner_dim, dim_out, bias=bias)
        # Optional dtype for both projections and the activation; None keeps the
        # input dtype. Set through LTXModel.set_compute_dtype.
        self.compute_dtype: mx.Dtype | None = None

    def __call__(self, x: mx.array) -> mx.array:
        if self.compute_dtype is not None:
            x = x.astype(self.compute_dtype)
        h = self.proj_in(x)
        # GELU tanh approx overflows fp16 for |h| > ~11; compute in bf16.
        if self.compute_dtype is not None and self.compute_dtype == mx.float16:
            h = nn.gelu_approx(h.astype(mx.bfloat16)).astype(mx.float16)
        else:
            h = nn.gelu_approx(h)
        return self.proj_out(h)
