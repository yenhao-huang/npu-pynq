"""Attention as INT8 contractions: scaled_dot_product_attention -> per-head aten._int_mm.

A scheme whose ``activation_ops`` names ``attention`` (schemes.py W8A8_ATTN)
quantizes attention's two products, Q·Kᵀ and P·V, whose operands are both
activations. They have no weight, so this is a stage of its own beside the
weight stages (calibrate, quantize, replace), in two steps:

    calibrate  run the float programs on the calibration inputs and record,
               per scaled_dot_product_attention node in graph order (the
               layer index; prefill and decode list their layers alike), the
               largest |Q|, |K| and |V|; scale = max(amax, eps) / qmax, a [1]
               float32 tensor each. P, a softmax row in [0, 1], has the fixed
               scale 1 / qmax.
    rewrite    replace every such node by ``_int8_attention`` (traced by the
               re-export into ATen ops), with the scales as buffers:

        Qq = quantize(Q, s_q)                   [H, T, D] INT8
        Kq = quantize(K, s_k)ᵀ per K/V head     [G, D, S] INT8
        Vq = quantize(V, s_v)                   [G, S, D] INT8
        per head h, its K/V head g = h // group:
          A_h = _int_mm(Qq[h], Kq[g])           [T, S] INT32
        P  = softmax(dequantize(A, s_q, s_k) * scale + mask)
        Pq = quantize(P, 1 / qmax)              [H, T, S] INT8
        per head h:
          C_h = _int_mm(Pq[h], Vq[g])           [T, D] INT32
        O  = dequantize(C, 1 / qmax, s_v)       [1, H, T, D]

    Only the GEMMs are per head; the elementwise work (quantize, dequantize,
    the softmax) runs once over every head, as 2-D tensors (the form
    quantize_per_tensor and dequantize take), so the CPU graph holds one
    kernel per step and layer rather than one per head.

Each _int_mm is an INT8 x INT8 -> INT32 GEMM whose right operand is known only
at run time: the claim rule's dynamic form (delegates/<device>/allow_op.h), so
a device takes it with A and B as its inputs. quantize and dequantize are the
custom ops of fx/custom_ops.py, the same arithmetic as for linear layers.

Grouped-query attention: when K and V reach the node as repeat_kv's copy
(unsqueeze(x, 2) -> expand -> reshape to H heads), the rewrite reads x, the
H / group K/V heads, so the copy is gone and each K/V head is quantized and
transposed once.
"""

from __future__ import annotations

import torch
from torch import fx

from src.export.frontend.quantization.fx import custom_ops

aten = torch.ops.aten
SDPA = aten.scaled_dot_product_attention.default
QUANTIZE = getattr(torch.ops, custom_ops.NAMESPACE).quantize_per_tensor.default
DEQUANTIZE = getattr(torch.ops, custom_ops.NAMESPACE).dequantize.default


def attention_nodes(gm: fx.GraphModule) -> list[fx.Node]:
    """The scaled_dot_product_attention nodes of ``gm``, in graph order."""
    return [n for n in gm.graph.nodes if n.op == 'call_function' and n.target == SDPA]


def parse(node: fx.Node) -> dict:
    """aten.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0,
    is_causal=False, *, scale=None, enable_gqa=False) by name; refuses what the
    integer form does not compute."""
    names = ('q', 'k', 'v', 'mask', 'dropout_p', 'is_causal')
    defaults = (None, None, None, None, 0.0, False)
    args = dict(zip(names, list(node.args) + list(defaults[len(node.args):])))
    args.update({k: v for k, v in node.kwargs.items() if k in ('attn_mask', 'dropout_p', 'is_causal')})
    if 'attn_mask' in args:
        args['mask'] = args.pop('attn_mask')
    args['scale'] = node.kwargs.get('scale')
    if args['dropout_p'] or args['is_causal'] or node.kwargs.get('enable_gqa', False):
        raise ValueError(f'{node.name}: INT8 attention takes no dropout, is_causal or enable_gqa; '
                         'the model passes an explicit mask')
    q = args['q'].meta['val']
    if q.dim() != 4 or q.shape[0] != 1:
        raise ValueError(f'{node.name}: INT8 attention expects Q as [1, heads, tokens, head_dim]')
    mask = args['mask']
    if mask is not None:
        shape = tuple(mask.meta['val'].shape)
        if len(shape) != 4 or shape[:2] != (1, 1):
            raise ValueError(f'{node.name}: INT8 attention expects the mask as [1, 1, tokens, slots]')
    return args


def kv_source(node: fx.Node, heads: int) -> tuple[fx.Node, int]:
    """(the K/V heads, group): repeat_kv's input when ``node`` is its copy, else (node, 1)."""
    if node.target in (aten.reshape.default, aten.view.default):
        expand = node.args[0]
        if isinstance(expand, fx.Node) and expand.target == aten.expand.default:
            unsqueeze = expand.args[0]
            if (isinstance(unsqueeze, fx.Node) and unsqueeze.target == aten.unsqueeze.default
                    and unsqueeze.args[1] == 2):
                source = unsqueeze.args[0]
                kv_heads = source.meta['val'].shape[1]
                if heads % kv_heads == 0:
                    return source, heads // kv_heads
    return node, 1


def calibrate(programs: dict[str, torch.export.ExportedProgram], calibration: dict[str, list[tuple]],
              qmax: int, eps: float) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Per attention layer (graph order), the [1] float32 scales of Q, K and V."""
    amax: dict[int, list[float]] = {}
    for name, inputs in calibration.items():
        gm = programs[name].module()
        layers = {n: (i, parse(n)) for i, n in enumerate(attention_nodes(gm))}

        class Observer(fx.Interpreter):
            def run_node(self, n):
                if n in layers:
                    index, args = layers[n]
                    seen = amax.setdefault(index, [0.0, 0.0, 0.0])
                    for j, key in enumerate(('q', 'k', 'v')):
                        seen[j] = max(seen[j], float(self.env[args[key]].detach().abs().amax()))
                return super().run_node(n)

        observer = Observer(gm)
        with torch.no_grad():
            for args in inputs:
                observer.run(*args)
    counts = {len(attention_nodes(ep.module())) for ep in programs.values()}
    if len(counts) > 1:
        raise ValueError(f'the programs have different numbers of attention layers: {sorted(counts)}')
    layers = counts.pop() if counts else 0
    missing = [i for i in range(layers) if i not in amax]
    if missing:
        raise ValueError(f'no calibration statistics for attention layers {missing}; '
                         'the calibration inputs must reach every layer')
    to_scale = lambda a: torch.clamp(torch.tensor([a], dtype=torch.float32), min=eps) / qmax
    return [tuple(to_scale(a) for a in amax[i]) for i in range(layers)]


def rewrite(programs: dict[str, torch.export.ExportedProgram],
            scales: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
            qmax: int) -> dict[str, torch.export.ExportedProgram]:
    """Every program with its attention nodes replaced by ``_int8_attention``; re-captured."""
    p_scale = torch.tensor([1.0 / qmax], dtype=torch.float32)
    out = {}
    for name, ep in programs.items():
        gm = ep.module()
        graph = gm.graph
        nodes = attention_nodes(gm)
        if len(nodes) != len(scales):
            raise ValueError(f'{name}: {len(nodes)} attention layers, {len(scales)} calibrated')
        buffers: dict[int, fx.Node] = {}

        def buffer(tensor: torch.Tensor, hint: str) -> fx.Node:
            if id(tensor) not in buffers:
                target = hint
                gm.register_buffer(target, tensor)
                buffers[id(tensor)] = target
            return graph.get_attr(buffers[id(tensor)])

        for index, node in enumerate(nodes):
            args = parse(node)
            q = args['q'].meta['val']
            heads, head_dim = q.shape[1], q.shape[3]
            k, group = kv_source(args['k'], heads)
            v, group_v = kv_source(args['v'], heads)
            if group != group_v:
                k, v, group = args['k'], args['v'], 1
            scale = args['scale'] if args['scale'] is not None else 1.0 / head_dim ** 0.5
            q_s, k_s, v_s = scales[index]
            with graph.inserting_before(node):
                consts = [buffer(t, f'attention_{index}_{part}_scale')
                          for t, part in ((q_s, 'q'), (k_s, 'k'), (v_s, 'v'))]
                consts.append(buffer(p_scale, 'attention_p_scale'))
                new = graph.call_function(_int8_attention, (args['q'], k, v, args['mask'], *consts,
                                                            float(scale), group, qmax))
            node.replace_all_uses_with(new)
            graph.erase_node(node)
        graph.eliminate_dead_code()
        gm.recompile()
        example_args, example_kwargs = ep.example_inputs
        with torch.no_grad():
            out[name] = torch.export.export(gm, example_args, example_kwargs, strict=False)
    return out


def _int8_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None,
                    q_scale: torch.Tensor, k_scale: torch.Tensor, v_scale: torch.Tensor,
                    p_scale: torch.Tensor, scale: float, group: int, qmax: int) -> torch.Tensor:
    """Attention with Q·Kᵀ and P·V as per-head INT8 GEMMs (see the module docstring).

    q [1, H, T, D]; k, v [1, H / group, S, D]; mask [1, 1, T, S] additive or None."""
    heads, tokens, dim = q.shape[1], q.shape[2], q.shape[3]
    kv_heads, slots = k.shape[1], k.shape[2]
    qa = QUANTIZE(q[0].reshape(heads * tokens, dim), q_scale, qmax).view(heads, tokens, dim)
    ka = QUANTIZE(k[0].reshape(kv_heads * slots, dim), k_scale, qmax)
    ka = ka.view(kv_heads, slots, dim).transpose(1, 2).contiguous()                     # [G, D, S]
    va = QUANTIZE(v[0].reshape(kv_heads * slots, dim), v_scale, qmax).view(kv_heads, slots, dim)
    acc = torch.stack([torch._int_mm(qa[h], ka[h // group]) for h in range(heads)])   # [H, T, S]
    scores = DEQUANTIZE(acc.view(heads * tokens, slots), q_scale, k_scale) * scale
    scores = scores.view(heads, tokens, slots)
    if mask is not None:
        scores = scores + mask[0]
    p = torch.softmax(scores, dim=-1)
    pa = QUANTIZE(p.reshape(heads * tokens, slots), p_scale, qmax).view(heads, tokens, slots)
    acc = torch.stack([torch._int_mm(pa[h], va[h // group]) for h in range(heads)])   # [H, T, D]
    out = DEQUANTIZE(acc.view(heads * tokens, dim), p_scale, v_scale)
    return out.view(1, heads, tokens, dim)
