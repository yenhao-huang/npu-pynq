"""The quantization stage: captured ExportedPrograms -> quantized ExportedPrograms.

    quantize({'decode': ep, 'prefill': ep}, 'w8a8', calibration={'prefill': [args, ...]})

export_graph captures each entry point before any decomposition, so every op
a scheme quantizes is still one node of the unlifted module (``ep.module()``):
aten.linear, aten.conv2d and aten.embedding read their weight through a
get_attr; aten.scaled_dot_product_attention has no weight. The stage runs in
three steps:

1. calibrate (fx/calibrator.py): from the scheme's parameters, computes every
   layer's Scales: a weight scale per output channel, and, for the scheme's
   calibrated_ops, an activation scale per quantized input (attention's Q, K,
   V) from the largest |value| seen while each program named in
   ``calibration`` ran on its argument tuples, in float, and per activation an
   op computes inside itself from its known bound (attention's softmax P);
   the scheme's dynamic_ops get no activation scale: their input's is
   computed per token at run time (step 3);
2. quantize (fx/quantizer/): Quantizer runs the scheme's QuantizedLayer
   (fx/quantizer/<scheme>.py) over every node of its ops (``schemes.py``): it
   lays each weight out and rounds it with its scale, once per weight (an op
   without a weight, attention, keeps its Calibrator scales as they are), and
   returns the plan, layer key -> QuantizedOp;
3. replace (fx/rewriter.py): in every program, each of those nodes gets its
   plan entry's tensors as buffers and quantize/dequantize around it, then
   becomes its integer form (aten._int_mm; attention's two products per
   head); a dynamic op's quantize computes its per-token scale in the graph;
   the module is re-captured with torch.export.

The three stages never import each other: they exchange plain data (the
scales, the plan) through this module, and share only fx/utils/share.py.
Each keeps to its job (docs/rules/filetree.md): every scale and statistic is
the Calibrator's, the Quantizer only quantizes weights, and only the
Rewriter changes the graph.

Scales and quantized weights are kept per layer, not per program: a layer
with a weight is keyed by its weight tensor, attention by the module that
calls it (fx/utils/share.py's layer_key). Decode and prefill share every
layer, so calibrating prefill alone gives decode the same activation scales,
and giving both the same tensors keeps to_mlir freezing one constant each.
"""

from __future__ import annotations

import torch

from src.export.frontend.quantization.fx.calibrator import Calibrator
from src.export.frontend.quantization.fx.quantizer.base import QuantizedLayer, Quantizer
from src.export.frontend.quantization.fx.quantizer.w8a8 import W8A8QuantizedLayer
from src.export.frontend.quantization.fx.rewriter import Rewriter
from src.export.frontend.quantization.fx.utils.share import OPS, Keep
from src.export.frontend.quantization.schemes import SCHEMES

# Scheme name -> how it quantizes each op. Its parameters are schemes.SCHEMES.
LAYERS: dict[str, type[QuantizedLayer]] = {'w8a8': W8A8QuantizedLayer, 'w8a8_dynamic': W8A8QuantizedLayer}


def quantize(programs: dict[str, torch.export.ExportedProgram], scheme: str,
             calibration: dict[str, list[tuple]] | None = None, keep: Keep | None = None
             ) -> dict[str, torch.export.ExportedProgram]:
    """Quantize every program with ``scheme``; return them re-captured, undecomposed.

    ``calibration`` maps a program's name to the argument tuples to calibrate
    it on; each one is passed as ``ep.module()(*args)``. ``keep`` picks the
    nodes of the scheme's ops to quantize; every other one stays float. None
    quantizes them all."""
    try:
        layer_class = LAYERS[scheme]
    except KeyError:
        raise ValueError(f'unknown quantization scheme {scheme!r}; '
                         f'known: {sorted(LAYERS)}') from None
    spec = SCHEMES[scheme]
    if not set(spec['calibrated_ops']) <= set(spec['ops']):
        raise ValueError(f"{scheme}: calibrated_ops {spec['calibrated_ops']} must be among its ops {spec['ops']}")
    uncalibrated = [op for op in spec['ops'] if not OPS[op].weight and op not in spec['calibrated_ops']]
    if uncalibrated:
        raise ValueError(f'{scheme}: {uncalibrated} have no weight, so all their scales are calibrated; '
                         'list them in calibrated_ops too')
    dynamic = tuple(spec.get('dynamic_ops', ()))
    if not set(dynamic) <= set(spec['ops']) or set(dynamic) & set(spec['calibrated_ops']):
        raise ValueError(f"{scheme}: dynamic_ops {dynamic} must be among its ops {spec['ops']} "
                         f"and not in calibrated_ops {spec['calibrated_ops']}")
    unsupported = [op for op in dynamic if not OPS[op].weight or OPS[op].inputs != ('input',)]
    if unsupported:
        raise ValueError(f'{scheme}: dynamic_ops {unsupported} need a weight and one input to quantize per token')
    scales = Calibrator(spec, keep).run(programs, calibration or {})                     # 1. statistics -> scales
    plan = Quantizer(layer_class(), spec['ops'], scales, keep).run(programs)             # 2. quantize weights with them
    return Rewriter(spec['ops'], plan, spec['activation_qmax'], keep,                    # 3. replace nodes
                    dynamic_ops=dynamic, eps=spec['eps']).run(programs)
