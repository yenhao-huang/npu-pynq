"""The ATen ops the export talks about, named once, and how to read a node of one.

    KINDS            op kind -> its ATen overload: the one place a kind is named
    kind_of(node)    the kind of an FX node, or None
    args_of(node)    the node's arguments by their ATen schema names, defaults filled in
    module_path(node) the path of the module that calls the node (model.layers.0.self_attn)

The quantization library (src/export/frontend/quantization/) names ops by
these kinds and reads their arguments with ``args_of``; so may a device's
ATen-level claim rule under src/vendors/. The two may not import each other
(docs/rules/lib/register_quant.md), so the shared vocabulary lives here: it
knows ATen and nothing else, no device and no scheme.

Adding an op is one entry in KINDS; the argument names are the schema's
(``torch.ops.aten.<op>.default._schema``), so no parser is written per op.
"""

from __future__ import annotations

import torch
from torch import fx

aten = torch.ops.aten

KINDS: dict[str, torch._ops.OpOverload] = {
    'linear': aten.linear.default,
    'conv2d': aten.conv2d.default,
    'batch_norm': aten.batch_norm.default,
    'embedding': aten.embedding.default,
    'attention': aten.scaled_dot_product_attention.default,
}

_KIND_OF = {target: kind for kind, target in KINDS.items()}


def kind_of(node) -> str | None:
    """The kind of ``node`` in KINDS, or None for any other node or value."""
    if not isinstance(node, fx.Node) or node.op != 'call_function':
        return None
    return _KIND_OF.get(node.target)


def args_of(node: fx.Node) -> dict:
    """``node``'s arguments by their schema names, positional or keyword, defaults filled in.

    A list argument (stride, padding, dilation) comes back as a tuple, so it
    compares equal to a tuple literal whether the graph or the schema gave it."""
    out = {}
    for i, arg in enumerate(node.target._schema.arguments):
        if arg.name in node.kwargs:
            value = node.kwargs[arg.name]
        elif not arg.kwarg_only and i < len(node.args):
            value = node.args[i]
        elif arg.has_default_value():
            value = arg.default_value
        else:
            raise ValueError(f'{node.name}: {node.target} has no argument {arg.name!r}')
        out[arg.name] = tuple(value) if isinstance(value, list) else value
    return out


def module_path(node: fx.Node) -> str:
    """The path of the innermost module that calls ``node`` (``model.layers.0.self_attn``), from
    torch.export's nn_module_stack; '' at the top level. Every program captured from the same
    model sees the same path."""
    stack = node.meta.get('nn_module_stack')
    return list(stack.values())[-1][0] if stack else ''
