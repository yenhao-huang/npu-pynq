"""The quantization schemes, as data: their parameters and the ops each one quantizes.

Values lie in [-qmax, qmax] unless qmin is given. ``ops`` names the layers a
scheme rewrites, framework independent: linear, conv2d, embedding, attention
(the four entries of fx/utils/share.py's OPS). ``calibrated_ops``, a subset of
``ops``, names those whose inputs are quantized with a static scale, which
calibration measures. ``dynamic_ops``, a subset of ``ops`` disjoint from
``calibrated_ops``, names those whose input is quantized with a scale per
token (per row of the contraction's [M, K] input) that the graph computes at
run time, so nothing is calibrated for them:

    s[m] = max(max_k |x[m, k]|, eps) / activation_qmax        [M] float32
    q    = clamp(round(x * reciprocal(s)[:, None]), -qmax, qmax)"""

EPS = 1e-8   # smallest scale denominator, before dividing by qmax

# W8A8: per-output-channel INT8 weights, quantized offline; static per-tensor
# INT8 activations, one scale per layer input, fixed by calibration (the
# largest |input| seen); both symmetric with zero point 0, round half to even.
# Attention's Q·Kᵀ and P·V become INT8 GEMMs of two activations (#228): Q, K
# and V get a calibrated scale per layer, P (a softmax row in [0, 1]) 1/127.
# On SmolLM2 that costs +0.0125 mean NLL in float, +0.093 on the board.
W8A8 = dict(name='w8a8', weight_bits=8, weight_qmax=127, weight_granularity='per_channel',
            activation_bits=8, activation_qmax=127, activation_granularity='per_tensor',
            activation_static=True, activation_calibration='max', zero_point=0,
            symmetric=True, rounding='half_even', eps=EPS,
            ops=('linear', 'conv2d', 'embedding', 'attention'),
            calibrated_ops=('linear', 'conv2d', 'attention'), dynamic_ops=())

# W8A8 dynamic (#244): W8A8's per-channel INT8 weights, but every linear and
# conv2d input quantized per token at run time (the dynamic_ops formula above),
# so one outlier token no longer sets the scale of every other token, which a
# static per-tensor scale does. The contractions are the same INT8 x INT8 ->
# INT32 GEMMs on constant weights as W8A8's; only the quantize ahead of each
# computes its scale. Attention keeps W8A8's
# calibrated static Q, K and V scales: a scale per row of V would not factor
# out of P·V.
W8A8_DYNAMIC = dict(W8A8, name='w8a8_dynamic', calibrated_ops=('attention',),
                    dynamic_ops=('linear', 'conv2d'))

# W4A8: group-wise INT4 weights in [-8, 7] (one scale per K group and output
# channel, scale = amax / 7) and dynamic per-token INT8 activations. Each group's INT32
# partial product is rescaled on its own, so the per-group scales stay exact.
W4A8 = dict(name='w4a8', weight_bits=4, weight_qmax=7, weight_qmin=-8, weight_granularity='per_group',
            groups=(8, 64, 128), activation_bits=8, activation_qmax=127,
            activation_granularity='per_token', symmetric=True, rounding='half_even', eps=EPS,
            calibrated_ops=())   # dynamic activations: nothing to calibrate

SCHEMES = {s['name']: s for s in (W8A8, W8A8_DYNAMIC, W4A8)}
