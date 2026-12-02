# Registering a quantization scheme

`src/export/frontend/quantization/` is a general library. It implements
quantization techniques and knows nothing about any accelerator.

## Rules

- Do not mention a device there, in names, comments or imports: no `npu`, no
  vendor path, no backend pass.
- Name a scheme and its granularity for what they do: `W8A8Config`,
  per-channel weights, per-tensor activations.
- A scheme's parameters (bits, range, granularity, rounding) and the ops it
  quantizes (`ops`, framework-neutral names: `linear`, `conv2d`, `embedding`)
  live in the library, in `schemes.py`. A vendor names the schemes its device accepts
  (`spec/quant.py`), and `pipeline.py` compares the names; neither imports the other.
- What a device can run belongs to the vendor and the back end. They match the
  graph the scheme produces; a scheme is never shaped around one device's pass.

## Adding a scheme

Schemes are applied with FX, in three stages that quantize.py wires
together: the Calibrator (`fx/calibrator.py`), the Quantizer
(`fx/quantizer/base.py`), which runs the scheme's QuantizedLayer
(`fx/quantizer/<scheme>.py`), and the Rewriter (`fx/rewriter.py`). Only the
QuantizedLayer is the scheme's; the rest is shared and knows no scheme.

Responsibilities are split by kind of work:

- the Calibrator computes every scale, from the scheme's parameters in
  `schemes.py` (eps, weight_qmax, activation_qmax, weight_granularity,
  activation_granularity): a per-channel weight scale for every layer (no
  calibration data needed) and a per-tensor activation scale for each
  calibrated layer, from the largest |input| seen on the calibration inputs.
  It refuses a granularity it does not implement;
- a QuantizedLayer only quantizes: it lays each weight out for its op and
  rounds it with the scale it is given, `clamp(round(w / scale), -qmax, qmax)`;
  it computes no scale;
- the Rewriter only edits the graph, in two passes:
  - b, `insert_qdq_op`, knows no op: it swaps the INT8 weight buffer in for
    the float weight and, for a layer with an activation scale, inserts
    `quant.quantize_per_tensor` before the op's activation input and
    `quant.dequantize` after the op, leaving the op and its other arguments
    as they are (`x -> quantize -> aten.linear(x_q, W_q, bias) -> dequantize`).
    That graph is never run;
  - a, `mismatch_type_handler`, holds one rule per op: it replaces each op
    that now reads INT8 operands with its integer form and moves the float
    bias after the dequantize (`x -> quantize -> aten._int_mm(x_q, W_q) ->
    dequantize -> + bias`). linear reshapes to 2-D around the contraction,
    conv2d pads and builds (ky, kx, c) patches (im2col) and goes back to
    NCHW, and the embedding becomes a lookup in the INT8 table times the row
    scale. These rules are for symmetric INT8 with zero point 0; a scheme
    that needs a different lowering adds its own rule there.

  qmax for the quantize comes from the scheme's parameters; the Rewriter
  never imports a quantizer.

1. Define the scheme in `schemes.py`, with the ops it quantizes in `ops`
   (names from `OPS` in `fx/utils/share.py`: `linear`, `conv2d`, `embedding`)
   and, in `calibrated_ops`, the subset whose input it quantizes with a
   static scale, which the Calibrator gives an activation scale. Its
   parameters (qmax, eps, granularities) are what the Calibrator computes
   the scales from.
   A new ATen op is first named in `KINDS` of `src/common/ops.py` (its kind
   and ATen overload), which also reads its node into arguments by their
   schema names (`args_of`); then it gets an `OPS` entry: which of those
   arguments are the activations it quantizes (`input` of linear) and
   whether it reads a `weight`. `src/common/` knows no device, so importing
   it keeps this library device-free.
2. Subclass `QuantizedLayer` (`fx/quantizer/base.py`) in
   `fx/quantizer/<scheme>.py` and override the method of each op in `ops`,
   named after the op: `linear(weight, scales)`, `conv2d(weight, scales)`,
   `embedding(weight, scales)`, where `scales` is the layer's `Scales`
   (`fx/utils/share.py`: weight_scale, and activation_scale for a calibrated
   op). Each lays the float weight out in the layout the Rewriter's integer
   form of the op reads, rounds it with `weight_scale`, and returns the
   layer's `QuantizedOp`: constants only (the INT8 weight, its scale and the
   activation scale), which become buffers in that order. Optionally
   override `check(kind, args)` to refuse a node.

   The base methods raise NotImplementedError, and the Quantizer refuses a
   layer that lacks a method for one of the scheme's ops. It calls `check`
   on every selected node and the op's method once per layer key, and
   returns the plan, layer key -> `QuantizedOp`. The module holds only the
   class: every helper is one of its members (`test_export_layering.py`
   checks there is no module-level function).
3. List the class by the scheme's name in `LAYERS` in `quantize.py`.
   Calibration inputs reach `quantize(programs, scheme, calibration)` from the
   config's `calibration:` block, which `pipeline.py` loads.
4. Test its numerics against an independent reference.

## Custom ops

`fx/custom_ops.py` defines the quantization steps that stay one node in the graph,
as `torch.library` custom ops in the `quant` namespace (no `aten`, no device
name): `quantize_per_tensor` (float activations to INT8 with one constant
scale) and `dequantize` (an INT32 accumulator times the activation and weight
scales). The contraction between them stays `aten._int_mm`.

- Each op has an eager implementation and a `register_fake`, so
  `torch.export` traces it and `ep.module()` runs it.
- A scheme's parameters (qmax) and calibrated scales are op arguments, never
  constants of the op, so they stay in `schemes.py` and the graph.
- torch-mlir imports a custom op as `torch.operator "torch.quant.<name>"`,
  which it cannot lower. `middle-end/torch/transforms/DecomposeQuantOps.cpp`
  expands each op into the ATen ops of its eager implementation, op for op,
  so compiled results equal PyTorch's arithmetic. Changing an op's arithmetic
  means changing both, and adding an op means adding its expansion there.

## Layout

```text
quantization/
|-- __init__.py           exports quantize
|-- schemes.py            the schemes as data: parameters and the ops each quantizes
|-- quantize.py           the stage driver: Calibrator -> stats -> Quantizer(scheme's layer) -> plan -> Rewriter
`-- fx/
    |-- custom_ops.py     the quant.* custom ops
    |-- utils/
    |   `-- share.py      what the stages share: the ATen op table (target, argument parsing),
    |                     select, parse, layer_key, attr, Scales and QuantizedOp
    |-- calibrator.py     Calibrator: every layer's Scales, from the scheme's parameters, the
    |                     float weights and the largest |input| seen on calibration inputs
    |-- rewriter.py       Rewriter: applies a plan to every program in two passes, b
    |                     insert_qdq_op (quantize/dequantize, INT8 weight; knows no op) and
    |                     a mismatch_type_handler (one integer-form rule per op), re-exports
    `-- quantizer/
        |-- base.py       QuantizedLayer (one method per op, and check) and Quantizer,
        |                 which runs a layer over every program (run -> plan)
        `-- <scheme>.py   one scheme's QuantizedLayer subclass, and nothing else: weight
                          layouts and rounding, the functions that replace each op
```

`schemes.py` and `quantize.py` stay at the top: the pipeline only calls
`quantize`. Everything that depends on how a scheme is applied lives in one
subpackage per framework (`fx/` today). Inside it the three stages are
decoupled: the Calibrator, the quantizers and the Rewriter never import each
other, and nothing under `fx/` imports `quantize.py`. They exchange plain
data, the scales and the plan, through `quantize.py`, and take what they
share from `fx/utils/share.py`. A second scheme adds a file under `quantizer/`; code two frameworks
need moves up only when the second framework actually needs it.

`src/test/tests/test_export_layering.py` enforces the first rule under Rules and the
stages' decoupling.
