"""The Calibrator: statistics in, every layer's scales out.

From a scheme's parameters (schemes.py: eps, weight_qmax, activation_qmax and
the two granularities) it computes, per layer key, a Scales:

    weight_scale       per_channel: max(amax, eps) / weight_qmax, amax over every
                       dim of the float32 weight but dim 0 (the output channel of
                       linear [out, in] and conv2d [Cout, Cin, kh, kw], the row of
                       an embedding table [V, H]); no calibration data needed;
                       None for an op without a weight (attention)
    activation_scale   per_tensor, for the scheme's calibrated_ops only: per
                       activation the op quantizes (OPS[kind].scales),
                       max(amax, eps) / activation_qmax, amax
                         - for an input (OPS[kind].inputs: input of linear and
                           conv2d; query, key, value of attention), the largest |value|
                           seen while the float programs ran on the
                           calibration inputs (torch.fx.Interpreter);
                         - for an activation the op computes inside itself
                           (OPS[kind].bounds: attention's softmax P), the bound
                           on its |value| (1), since the float graph never
                           holds it;
                       [1] float32 for linear and conv2d, and for an op
                       without a weight a tuple of [1] tensors (attention's Q,
                       K, V, P)

Every number the later stages use is decided here, from statistics and the
scheme: the Quantizer only rounds weights with these scales, the Rewriter
only puts them in the graph (docs/rules/filetree.md).

Statistics are keyed by layer (``layer_key``): a layer with a weight by where
the weight's data lives, attention by the module that calls it. Every program
captured from the model has the same keys, so calibrating an LLM's prefill
gives decode its scales too.
"""

from __future__ import annotations

import torch
from torch import fx

from src.export.frontend.quantization.fx.utils.share import OPS, Keep, Scales, layer_key, layer_name, parse, select, weight_of


class Calibrator:
    """Holds the scheme's parameters and the largest |input| seen per layer key."""

    def __init__(self, scheme: dict, keep: Keep | None = None) -> None:
        if scheme['weight_granularity'] != 'per_channel':
            raise ValueError(f"{scheme['name']}: weight granularity {scheme['weight_granularity']!r} "
                             "is not implemented; the Calibrator computes per_channel")
        if scheme['calibrated_ops'] and scheme['activation_granularity'] != 'per_tensor':
            raise ValueError(f"{scheme['name']}: activation granularity {scheme['activation_granularity']!r} "
                             "is not implemented; the Calibrator computes per_tensor")
        self.scheme = scheme
        self.keep = keep                           # which nodes are quantized (share.Keep)
        self.amax: dict[tuple, list[float]] = {}   # layer key -> largest |value| seen, per OPS[kind].inputs

    def run(self, programs: dict[str, torch.export.ExportedProgram],
            calibration: dict[str, list[tuple]]) -> dict[tuple, Scales]:
        """Observe the calibration inputs, then return the Scales of every layer of the scheme's ops."""
        self.observe(programs, calibration)
        scheme = self.scheme
        scales: dict[tuple, Scales] = {}
        for ep in programs.values():
            gm = ep.module()
            for node in select(gm, scheme['ops'], self.keep):
                kind, args = parse(node)
                key = layer_key(gm, kind, args)
                if key in scales:
                    continue
                activation = None
                if kind in scheme['calibrated_ops']:
                    if key not in self.amax:
                        raise ValueError(f'no calibration statistics for {kind} layer {layer_name(kind, args)}; '
                                         f"{scheme['name']} needs calibration inputs that reach every layer")
                    amax = self.amax[key] + [bound for _, bound in OPS[kind].bounds]
                    parts = [self.activation_scale(a) for a in amax]          # per OPS[kind].scales
                    activation = torch.cat(parts) if OPS[kind].weight else tuple(parts)
                weight = weight_of(gm, kind, args)
                scales[key] = Scales(None if weight is None else self.weight_scale(weight), activation)
        return scales

    def observe(self, programs: dict[str, torch.export.ExportedProgram],
                calibration: dict[str, list[tuple]]) -> None:
        """Run each program named in ``calibration`` on its argument tuples, in float, recording
        each calibrated layer's largest |value| of every input in OPS[kind].inputs (a
        convolution's before its padding, which adds zeros only)."""
        for name, inputs in calibration.items():
            gm = programs[name].module()
            layers = {}
            for n in select(gm, self.scheme['calibrated_ops'], self.keep):
                kind, args = parse(n)
                layers[n] = (layer_key(gm, kind, args), [args[i] for i in OPS[kind].inputs])
            amax = self.amax

            class Observer(fx.Interpreter):
                def run_node(self, n):
                    if n in layers:
                        key, inputs = layers[n]
                        seen = amax.setdefault(key, [0.0] * len(inputs))
                        for i, x in enumerate(inputs):
                            seen[i] = max(seen[i], float(self.env[x].detach().abs().amax()))
                    return super().run_node(n)

            observer = Observer(gm)
            with torch.no_grad():
                for args in inputs:
                    observer.run(*args)

    def weight_scale(self, weight: torch.Tensor) -> torch.Tensor:
        """Per output channel: [N] float32, N = the weight's dim 0."""
        w = weight.detach().to(torch.float32)
        amax = w.abs().amax(dim=tuple(range(1, w.dim())))
        return (torch.clamp(amax, min=self.scheme['eps']) / self.scheme['weight_qmax']).to(torch.float32)

    def activation_scale(self, amax: float) -> torch.Tensor:
        """Per tensor: the largest |input| -> [1] float32."""
        return torch.clamp(torch.tensor([amax], dtype=torch.float32), min=self.scheme['eps']) / \
            self.scheme['activation_qmax']
