"""What the FX stages share: the ATen ops a scheme can quantize, node helpers, and the data they pass.

export_graph captures each entry point undecomposed, so every op a scheme
quantizes is one aten.linear, aten.conv2d, aten.embedding or
aten.scaled_dot_product_attention node of the unlifted module
(``ep.module()``); the first three read their weight through a get_attr,
attention has no weight. ``OPS`` says, per op name (schemes.py's ``ops``),
which node that is, how to read its arguments and which of them are the
activations a calibrated op quantizes; ``select``, ``parse`` and
``layer_key`` find the nodes, read them and name their layers. ``Scales``
(Calibrator -> Quantizer) and ``QuantizedOp`` (Quantizer -> Rewriter) are what
the stages pass on, one per layer key.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import torch
from torch import fx

aten = torch.ops.aten


def _linear(node: fx.Node) -> dict:
    # aten.linear(x, weight, bias=None)
    x, w, b = list(node.args) + [None] * (3 - len(node.args))
    return {'x': x, 'weight': w, 'bias': b}


def _conv2d(node: fx.Node) -> dict:
    # aten.conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)
    defaults = [None, None, None, [1, 1], [0, 0], [1, 1], 1]
    x, w, b, stride, padding, dilation, groups = list(node.args) + defaults[len(node.args):]
    return {'x': x, 'weight': w, 'bias': b, 'stride': tuple(stride), 'padding': tuple(padding),
            'dilation': tuple(dilation), 'groups': groups}


def _embedding(node: fx.Node) -> dict:
    # aten.embedding(weight, ids, ...)
    w, ids = node.args[:2]
    return {'weight': w, 'ids': ids}


def _attention(node: fx.Node) -> dict:
    # aten.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
    #                                   *, scale=None, enable_gqa=False)
    defaults = [None, None, None, None, 0.0, False]
    q, k, v, mask, dropout_p, is_causal = list(node.args) + defaults[len(node.args):]
    kw = node.kwargs
    return {'q': q, 'k': k, 'v': v, 'mask': kw.get('attn_mask', mask),
            'dropout_p': kw.get('dropout_p', dropout_p), 'is_causal': kw.get('is_causal', is_causal),
            'scale': kw.get('scale'), 'enable_gqa': kw.get('enable_gqa', False),
            'module': _module(node)}


def _module(node: fx.Node) -> tuple[str, int]:
    """Where a node without a weight sits in the model: (the path of the innermost module that
    calls it, from torch.export's nn_module_stack, '' at the top level; how many nodes of its
    kind that module called before it). Every program captured from the same model sees the
    same path, so this names the layer in prefill and decode alike."""
    def path(n: fx.Node) -> str:
        stack = n.meta.get('nn_module_stack')
        return list(stack.values())[-1][0] if stack else ''

    here, before = path(node), 0
    for n in node.graph.nodes:
        if n is node:
            break
        if n.op == 'call_function' and n.target == node.target and path(n) == here:
            before += 1
    return here, before


class AtenOp(NamedTuple):
    """One op a scheme can quantize, at the ATen level."""
    target: object                      # the aten node
    parse: Callable[[fx.Node], dict]    # the node -> its arguments by name; 'weight' is the get_attr
                                        # node of an op with a weight, 'module' (_module) names the
                                        # layer of one without
    inputs: tuple[str, ...] = ()        # the activation arguments a calibrated op quantizes; the
                                        # Calibrator measures each
    weight: bool = True                 # whether the op reads a weight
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
    'linear': AtenOp(aten.linear.default, _linear, ('x',)),
    'conv2d': AtenOp(aten.conv2d.default, _conv2d, ('x',)),
    'embedding': AtenOp(aten.embedding.default, _embedding),
    # P = softmax(Q·Kᵀ * scale + mask) is a probability: |P| <= 1.
    'attention': AtenOp(aten.scaled_dot_product_attention.default, _attention, ('q', 'k', 'v'),
                        weight=False, bounds=(('p', 1.0),)),
}
# A node's target -> its op name in OPS.
OP_NAMES = {op.target: name for name, op in OPS.items()}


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


def select(gm: fx.GraphModule, ops) -> list[fx.Node]:
    """The nodes of ``gm`` that the op names ``ops`` cover, in graph order."""
    targets = {OPS[op].target for op in ops}
    return [n for n in gm.graph.nodes if n.op == 'call_function' and n.target in targets]


def parse(node: fx.Node) -> tuple[str, dict]:
    """``node``'s op name and its arguments by name."""
    kind = OP_NAMES[node.target]
    return kind, OPS[kind].parse(node)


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
