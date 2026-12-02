"""What the FX stages share: the ATen ops a scheme can quantize, node helpers, and the data they pass.

export_graph captures each entry point undecomposed, so every op a scheme
quantizes is one aten.linear, aten.conv2d, aten.embedding or
aten.scaled_dot_product_attention node of the unlifted module
(``ep.module()``); the first three read their weight through a get_attr,
attention has no weight. An op is named by its kind and read by its ATen
schema argument names, both from src/common/ops.py (KINDS, args_of). ``OPS``
says, per kind a scheme can quantize (schemes.py's ``ops``), which arguments
are the activations a calibrated op quantizes; ``select``, ``parse`` and
``layer_key`` find the nodes, read them and name their layers. ``Scales``
(Calibrator -> Quantizer) and ``QuantizedOp`` (Quantizer -> Rewriter) are what
the stages pass on, one per layer key.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import torch
from torch import fx

from src.common.ops import args_of, kind_of, module_path


def _module(node: fx.Node) -> tuple[str, int]:
    """Where a node without a weight sits in the model: (the path of the innermost module that
    calls it, src/common/ops.py module_path; how many nodes of its kind that module called
    before it). Every program captured from the same model sees the same path, so this names
    the layer in prefill and decode alike."""
    here, before = module_path(node), 0
    for n in node.graph.nodes:
        if n is node:
            break
        if n.op == 'call_function' and n.target == node.target and module_path(n) == here:
            before += 1
    return here, before


class QuantOp(NamedTuple):
    """What quantizing one op kind takes, beyond its node (src/common/ops.py reads that)."""
    inputs: tuple[str, ...] = ()        # the activation arguments (schema names) a calibrated op
                                        # quantizes; the Calibrator measures each
    weight: bool = True                 # whether the op reads a weight (its 'weight' argument, a
                                        # get_attr); one without is named by _module
    bounds: tuple[tuple[str, float], ...] = ()
                                        # activations the op computes inside itself (not in the
                                        # float graph) and quantizes, each with the bound on its
                                        # |value|, which the Calibrator takes as its amax

    @property
    def scales(self) -> tuple[str, ...]:
        """The names of an op's activation scales, in order: its inputs, then its bounded
        activations. For an op without a weight, the buffers its Rewriter rule reads."""
        return self.inputs + tuple(name for name, _ in self.bounds)


OPS = {
    'linear': QuantOp(('input',)),
    'conv2d': QuantOp(('input',)),
    'embedding': QuantOp(),
    # P = softmax(Q·Kᵀ * scale + mask) is a probability: |P| <= 1.
    'attention': QuantOp(('query', 'key', 'value'), weight=False, bounds=(('p', 1.0),)),
}


class Scales(NamedTuple):
    """One layer's scales, as the Calibrator computes them and a QuantizedLayer uses them."""
    weight_scale: torch.Tensor | None              # [N] float32, one per output channel (per row for a
                                                   # table); None for an op without a weight
    activation_scale: torch.Tensor | tuple[torch.Tensor, ...] | None = None
                                                   # [1] float32 for linear and conv2d; for an op without
                                                   # a weight, one [1] tensor per OPS[kind].scales
                                                   # (attention: Q, K, V, P), which the plan takes as it
                                                   # is; None when the inputs are not quantized


class QuantizedOp(NamedTuple):
    """One layer's constants, as a QuantizedLayer makes them and the Rewriter puts them in (a plan entry)."""
    weight: torch.Tensor | None                    # INT8, in the layout the Rewriter's integer form reads;
                                                   # None for an op without a weight
    weight_scale: torch.Tensor | None              # [N] float32; None without a weight
    activation_scale: torch.Tensor | tuple[torch.Tensor, ...] | None = None
                                                   # [1] float32 for linear and conv2d; for an op without
                                                   # a weight, one [1] tensor per OPS[kind].scales
                                                   # (attention: Q, K, V, P); None when the input is not
                                                   # quantized

    def tensors(self) -> tuple[torch.Tensor, ...]:
        """The tensors that become buffers, in this order: {weight}_{op}_{i} for an op with a
        weight, one per OPS[kind].scales for an op without."""
        out: list[torch.Tensor] = []
        for t in self:
            if t is not None:
                out.extend(t if isinstance(t, tuple) else (t,))
        return tuple(out)


Keep = Callable[[fx.Node], bool]
"""Which nodes of the scheme's ops to quantize; the rest stay float. None keeps every node."""


def select(gm: fx.GraphModule, ops, keep: Keep | None = None) -> list[fx.Node]:
    """The nodes of ``gm`` that the op names ``ops`` cover and ``keep`` accepts, in graph order."""
    kinds = set(ops)
    return [n for n in gm.graph.nodes if kind_of(n) in kinds and (keep is None or keep(n))]


def parse(node: fx.Node) -> tuple[str, dict]:
    """``node``'s op name and its arguments by schema name (src/common/ops.py args_of); an op
    without a weight also gets 'module' (_module), which names its layer."""
    kind = kind_of(node)
    args = args_of(node)
    if not OPS[kind].weight:
        args['module'] = _module(node)
    return kind, args


def layer_key(gm: fx.GraphModule, kind: str, args: dict) -> tuple:
    """The key of a parsed node's layer: its op name and where its float weight's data lives.

    Taken before any transpose or permute. The same parameter reaches every
    program as the same storage, so this names a layer's weight across
    programs, unlike its module path; a weight two kinds of op use (a tied
    lm_head and embedding) has one key per kind.

    An op without a weight (attention) is named by the module that calls it
    (``_module``), which every program captured from the model shares. A layer
    only one program has gets a key the Calibrator has no statistics for, and
    is refused there."""
    if not OPS[kind].weight:
        return (kind, *args['module'])
    weight = args['weight']
    if weight.op != 'get_attr':
        raise ValueError(f'{kind} weight {weight.name} is not a constant of the model')
    t = attr(gm, weight.target)
    return (kind, t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape), tuple(t.stride()))


def layer_name(kind: str, args: dict) -> str:
    """A parsed node's layer, as a name: its weight's, or, without a weight, its module path,
    op and place in the module (``model.layers.0.self_attn.attention_0``)."""
    if OPS[kind].weight:
        return args['weight'].target
    path, place = args['module']
    return f'{path}.{kind}_{place}' if path else f'{kind}_{place}'


def weight_of(gm: fx.GraphModule, kind: str, args: dict) -> torch.Tensor | None:
    """A parsed node's float weight, or None for an op without one."""
    return attr(gm, args['weight'].target) if OPS[kind].weight else None


def attr(gm: fx.GraphModule, target: str) -> torch.Tensor:
    """The tensor a get_attr ``target`` names."""
    obj = gm
    for part in target.split('.'):
        obj = getattr(obj, part)
    return obj
