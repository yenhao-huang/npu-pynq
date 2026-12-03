"""Custom torch.library ops for quantization, in the ``quant`` namespace.

    quant::quantize_per_tensor(x, scale, qmax) -> q
        float32 x, [1] float32 scale -> int8 q of x's shape, symmetric, zero point 0:
        q = clamp(round(x * (1 / scale)), -qmax, qmax)        round half to even
        scale is fixed: a constant the Calibrator computed at export (static)

    quant::dequantize(acc, x_scale, w_scale) -> y
        [M, N] int32, [M] or [1] x_scale, [N] w_scale -> [M, N] float32:
        y = float(acc) * x_scale[:, None] * w_scale[None, :]

    quant::dynamic_compute_token_scale(x, qmax, eps) -> scale
        [M, K] float32 -> [M] float32, one activation scale per row (token),
        computed at run time (schemes.py's dynamic_ops):
        scale = clamp(amax(|x|, dim=1), min=eps) / qmax

    quant::quantize_per_token(x, scale, qmax) -> q
        [M, K] float32, [M] float32 scale -> [M, K] int8, quantize_per_tensor's
        arithmetic with a scale per row:
        q = clamp(round(x * reciprocal(scale)[:, None]), -qmax, qmax)
        scale is a variable: dynamic_compute_token_scale(x), computed at run time (dynamic)

A static layer and a dynamic one differ only in where the scale comes from:

    static    quantize_per_tensor(x, s) -> _int_mm(q, W) -> dequantize(acc, s, w_s)
    dynamic   dynamic_compute_token_scale(x) -> quantize_per_token(x, s)
                -> _int_mm(q, W) -> dequantize(acc, s, w_s)

A dynamic layer reads s twice, in quantize_per_token and in dequantize, so
the scale is an op of its own rather than a second result of the quantize.

torch.export traces each one as a single node (``register_fake`` gives its
output shapes) and run_decompositions keeps it, because a custom op has no
decomposition. torch-mlir imports it as ``torch.operator "torch.quant.<name>"``;
the middle end's DecomposeQuantOps expands it into the torch-dialect ops of
the arithmetic above before lowering. The eager implementations here and that
expansion must stay the same arithmetic, op for op.

scale and qmax are arguments, not constants of the op, so a scheme's
parameters stay in schemes.py and its calibrated scales in the graph.
"""

from __future__ import annotations

import torch

NAMESPACE = 'quant'


@torch.library.custom_op(f'{NAMESPACE}::quantize_per_tensor', mutates_args=())
def quantize_per_tensor(x: torch.Tensor, scale: torch.Tensor, qmax: int) -> torch.Tensor:
    return torch.clamp(torch.round(x * (1.0 / scale)), -qmax, qmax).to(torch.int8)


@quantize_per_tensor.register_fake
def _(x: torch.Tensor, scale: torch.Tensor, qmax: int) -> torch.Tensor:
    return torch.empty_like(x, dtype=torch.int8)


@torch.library.custom_op(f'{NAMESPACE}::dynamic_compute_token_scale', mutates_args=())
def dynamic_compute_token_scale(x: torch.Tensor, qmax: int, eps: float) -> torch.Tensor:
    return torch.clamp(torch.amax(torch.abs(x), dim=1), min=eps) / qmax


@dynamic_compute_token_scale.register_fake
def _(x: torch.Tensor, qmax: int, eps: float) -> torch.Tensor:
    return x.new_empty((x.shape[0],))


@torch.library.custom_op(f'{NAMESPACE}::quantize_per_token', mutates_args=())
def quantize_per_token(x: torch.Tensor, scale: torch.Tensor, qmax: int) -> torch.Tensor:
    inverse = torch.unsqueeze(torch.reciprocal(scale), 1)
    return torch.clamp(torch.round(x * inverse), -qmax, qmax).to(torch.int8)


@quantize_per_token.register_fake
def _(x: torch.Tensor, scale: torch.Tensor, qmax: int) -> torch.Tensor:
    return torch.empty_like(x, dtype=torch.int8)


@torch.library.custom_op(f'{NAMESPACE}::dequantize', mutates_args=())
def dequantize(acc: torch.Tensor, x_scale: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    return acc.to(torch.float32) * x_scale[:, None] * w_scale[None, :]


@dequantize.register_fake
def _(acc: torch.Tensor, x_scale: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(acc, dtype=torch.float32)
