"""The Rewriter: scheme-agnostic graph surgery from a plan (layer key -> QuantizedOp), in two passes.

    b. insert_qdq_op          x -> quant.quantize_per_tensor -> aten.linear(x_q, W_q, bias)
                                -> quant.dequantize(., s_a, s_w)
    a. mismatch_type_handler  x -> quant.quantize_per_tensor -> aten._int_mm(x_q, W_q)
                                -> quant.dequantize(., s_a, s_w) -> + bias

An op of the scheme's dynamic_ops (schemes.py) has no activation scale in the
plan; pass b computes one per token instead, and pass a gives both nodes the
contraction's [M, K] rows:

    x -> _token_scale -> s [M]
    x -> _quantize_rows(., s) -> aten._int_mm(x_q, W_q) -> quant.dequantize(., s, s_w) -> + bias

Pass b knows no op. It registers every plan entry's tensors as buffers. For an
op with a weight it swaps the INT8 weight buffer in for the float weight and,
for a layer with an activation scale, inserts the quantize before the op's
activation input and the dequantize after the op. The op and its other
arguments (the bias too) are untouched, so the graph in between is never run
(an aten.linear on INT8 operands would overflow); it only has to be a valid FX
graph for pass a. An op without a weight quantizes inputs it computes itself,
so its rule in pass a places its quantizes from its buffers.

Pass a holds one rule per op: it replaces each op that now consumes INT8
operands with its integer form (symmetric INT8, zero point 0, for every
scheme; a scheme that needs another lowering adds its rule here):

    linear      the input reshaped to 2-D before the quantize, aten._int_mm, the
                float bias added after the dequantize, the result reshaped back
    conv2d      pad + im2col in (ky, kx, c) order before the quantize (the order
                the quantizer lays the conv weight out in), aten._int_mm, the
                float bias added after the dequantize, the result back to NCHW;
                ungrouped and undilated only
    embedding   no activation quantization, so pass b only swapped in the INT8
                table; the lookup becomes rows of that table times their row
                scale
    attention   Q·Kᵀ and P·V as per-head INT8 GEMMs of two activations (aten._int_mm
                whose right operand is known only at run time: the claim rule's
                dynamic form, delegates/<device>/allow_op.h), with
                the scales of OPS['attention'].scales as buffers
                <module path>_attention_<i>_{query,key,value,p}_scale:

        Qq = quantize(Q, s_q)                   [H, T, D] INT8
        Kq = quantize(K, s_k)ᵀ per K/V head     [G, D, S] INT8
        Vq = quantize(V, s_v)                   [G, S, D] INT8
        per head h, its K/V head g = h // group:
          A_h = _int_mm(Qq[h], Kq[g])           [T, S] INT32
        P  = softmax(dequantize(A, s_q, s_k) * scale + mask)
        Pq = quantize(P, s_p)                   [H, T, S] INT8
        per head h:
          C_h = _int_mm(Pq[h], Vq[g])           [T, D] INT32
        O  = dequantize(C, s_p, s_v)            [1, H, T, D]

                Only the GEMMs are per head; the elementwise work runs once
                over every head as 2-D tensors (the form quantize_per_tensor
                and dequantize take). K and V may have fewer heads than Q
                (enable_gqa); when they reach the node as repeat_kv's copy
                (unsqueeze(x, 2) -> expand -> reshape to H heads), the rule
                reads x, so each K/V head is quantized and transposed once.
                The mask is additive or boolean, broadcast to [1, H, T, S];
                is_causal is the lower-triangular boolean mask. Batch 1, no
                dropout

The layout steps are the ``_rows`` ... ``_int8_attention`` functions below, which the
re-export traces into ATen ops. The Rewriter decides no quantization number:
the tensors are the plan's, and qmax (for quantize_per_tensor) is the scheme's
(attention's softmax scale, 1 / sqrt(head_dim) by default, is SDPA's own). A
dynamic op's scale is computed at run time by ``_token_scale``, the
Calibrator's activation_scale formula applied to each row, with the scheme's
qmax and eps.
"""

from __future__ import annotations

import operator

import torch
from torch import fx

from src.export.frontend.quantization.fx import custom_ops
from src.export.frontend.quantization.fx.utils.share import OPS, Keep, QuantizedOp, attr, layer_key, layer_name, parse, select
from src.export.frontend.quantization.schemes import EPS

# The custom ops' overloads, which a graph node calls (fx/custom_ops.py registers them).
QUANTIZE = getattr(torch.ops, custom_ops.NAMESPACE).quantize_per_tensor.default
DEQUANTIZE = getattr(torch.ops, custom_ops.NAMESPACE).dequantize.default
aten = torch.ops.aten


class Rewriter:
    """Rewrites every node of ``ops`` in each program in passes b then a; re-captures."""

    def __init__(self, ops, plan: dict[tuple, QuantizedOp], qmax: int, keep: Keep | None = None,
                 dynamic_ops=(), eps: float = EPS) -> None:
        self.ops = tuple(ops)          # the op names whose nodes are rewritten
        self.plan = plan               # layer key -> QuantizedOp
        self.qmax = qmax               # the scheme's activation_qmax
        self.keep = keep               # which nodes are rewritten (share.Keep)
        self.dynamic_ops = tuple(dynamic_ops)   # ops whose input is quantized per token at run time
        self.eps = eps                 # the scheme's eps, for a per-token scale
        self.gm: fx.GraphModule | None = None   # the module being rewritten
        self.inserted: list[dict] = []          # per rewritten node, what pass b inserted, for pass a

    def run(self, programs: dict[str, torch.export.ExportedProgram]
            ) -> dict[str, torch.export.ExportedProgram]:
        out = {}
        for name, ep in programs.items():
            self.gm = ep.module()
            self.insert_qdq_op()
            self.mismatch_type_handler()
            self.finish()
            args, kwargs = ep.example_inputs
            with torch.no_grad():
                out[name] = torch.export.export(self.gm, args, kwargs, strict=False)
        return out

    # --- b ----------------------------------------------------------------------------

    def insert_qdq_op(self) -> None:
        """Pass b, knowing no op: every plan entry's tensors as buffers; for an op with a weight,
        the INT8 weight buffer in place of the float weight and, for a layer with an activation
        scale, the quantize before its input and the dequantize after."""
        graph, self.inserted = self.gm.graph, []
        for node in select(self.gm, self.ops, self.keep):
            kind, args = parse(node)
            key = layer_key(self.gm, kind, args)
            if key not in self.plan:
                raise KeyError(f'no plan entry for {kind} layer {layer_name(kind, args)}; '
                               'the plan must cover every node of the ops being replaced')
            if not OPS[kind].weight:
                with graph.inserting_before(node):
                    buffers = tuple(self._buffer(f'{layer_name(kind, args)}_{name}_scale', t)
                                    for name, t in zip(OPS[kind].scales, self.plan[key].tensors(), strict=True))
                self.inserted.append(dict(node=node, kind=kind, args=args, buffers=buffers))
                continue
            weight = args['weight'].target
            entry = dict(node=node, kind=kind, args=args, shape=tuple(attr(self.gm, weight).shape))
            self.inserted.append(entry)
            with graph.inserting_before(node):
                entry['buffers'] = buffers = tuple(self._buffer(f'{weight}_{kind}_{i}', t)
                                                   for i, t in enumerate(self.plan[key].tensors()))
            node.replace_input_with(args['weight'], buffers[0])
            dynamic = kind in self.dynamic_ops
            if dynamic and self.plan[key].activation_scale is not None:
                raise ValueError(f'{layer_name(kind, args)}: a dynamic {kind} takes no calibrated activation scale')
            if self.plan[key].activation_scale is None and not dynamic:
                continue
            w_scale = buffers[1]
            with graph.inserting_before(node):
                if dynamic:
                    entry['scale'] = x_scale = graph.call_function(
                        _token_scale, (args['input'], self.qmax, self.eps))
                    entry['quantize'] = graph.call_function(_quantize_rows,
                                                            (args['input'], x_scale, self.qmax))
                else:
                    x_scale = buffers[2]
                    entry['quantize'] = graph.call_function(QUANTIZE,
                                                            (args['input'], x_scale, self.qmax))
            node.replace_input_with(args['input'], entry['quantize'])
            users = list(node.users)
            with graph.inserting_after(node):
                entry['dequantize'] = graph.call_function(DEQUANTIZE, (node, x_scale, w_scale))
            for user in users:
                user.replace_input_with(node, entry['dequantize'])

    # --- a ----------------------------------------------------------------------------

    def mismatch_type_handler(self) -> None:
        """Pass a, one rule per op: each op on INT8 operands becomes its integer form, and a
        contraction's float bias moves after the dequantize (see the module docstring)."""
        graph = self.gm.graph
        for entry in self.inserted:
            if entry['kind'] == 'attention':
                self._attention(entry)
                continue
            node, kind, args, buffers = entry['node'], entry['kind'], entry['args'], entry['buffers']
            if kind == 'embedding':
                with graph.inserting_before(node):
                    new = graph.call_function(_lookup, (args['indices'], *buffers))
                node.replace_all_uses_with(new)
                graph.erase_node(node)
                continue
            quantize, last, x = entry['quantize'], entry['dequantize'], args['input']
            k, n = attr(self.gm, buffers[0].target).shape           # the INT8 weight's [K, N]
            if kind == 'linear':
                rows, back = (_rows, (x, k)), (_unrows, (x, n))
            else:
                if args['groups'] != 1 or args['dilation'] != (1, 1):
                    raise ValueError(f'{layer_name(kind, args)}: INT8 conv2d supports ungrouped, '
                                     'undilated convolutions only')
                layout = (entry['shape'][2:], args['stride'], args['padding'])
                rows, back = (_im2col, (x, *layout)), (_col2im, (x, *layout, n))
            with graph.inserting_before(entry.get('scale', quantize)):
                matrix = graph.call_function(rows[0], rows[1])
            for reader in (entry.get('scale'), quantize):
                if reader is not None:
                    reader.update_arg(0, matrix)
            with graph.inserting_before(node):
                product = graph.call_function(torch._int_mm, (quantize, buffers[0]))
            node.replace_all_uses_with(product)
            graph.erase_node(node)
            users = list(last.users)
            if args['bias'] is not None:
                with graph.inserting_after(last):
                    last = graph.call_function(operator.add, (last, args['bias']))
            with graph.inserting_after(last):
                result = graph.call_function(back[0], (last, *back[1]))
            for user in users:
                user.replace_input_with(entry['dequantize'], result)

    def _attention(self, entry: dict) -> None:
        """Pass a's attention rule: the node becomes ``_int8_attention`` on the K/V heads, its
        buffers the Q, K, V and P scales (OPS['attention'].scales)."""
        graph, node, args = self.gm.graph, entry['node'], entry['args']
        name = layer_name(entry['kind'], args)
        if args['dropout_p']:
            raise ValueError(f'{name}: INT8 attention takes no dropout')
        q = args['query'].meta['val']
        if q.dim() != 4 or q.shape[0] != 1:
            raise ValueError(f'{name}: INT8 attention expects Q as [1, heads, tokens, head_dim]')
        heads, head_dim = q.shape[1], q.shape[3]
        k, v = _kv_heads(args['key'], heads), _kv_heads(args['value'], heads)
        if k.meta['val'].shape[1] != v.meta['val'].shape[1]:
            # Only one is repeat_kv's copy: keep both as copied, exact but each K/V head is then
            # quantized once per query head.
            k, v = args['key'], args['value']
        kv_heads = k.meta['val'].shape[1]
        if heads % kv_heads:
            raise ValueError(f'{name}: {heads} query heads do not share {kv_heads} K/V heads evenly')
        scale = args['scale'] if args['scale'] is not None else 1.0 / head_dim ** 0.5
        with graph.inserting_before(node):
            new = graph.call_function(_int8_attention, (args['query'], k, v, args['attn_mask'], *entry['buffers'],
                                                        float(scale), bool(args['is_causal']), self.qmax))
        node.replace_all_uses_with(new)
        graph.erase_node(node)

    # --- after both passes -------------------------------------------------------------

    def finish(self) -> None:
        """Drop dead nodes and the float weights no node reads, recompile.

        Without this, the re-export would keep the float weights."""
        gm = self.gm
        gm.graph.eliminate_dead_code()
        used = {n.target for n in gm.graph.nodes if n.op == 'get_attr'}
        # remove_duplicate=False lists every name of a tied weight (lm_head and the embedding).
        for name, _ in [*gm.named_parameters(remove_duplicate=False), *gm.named_buffers(remove_duplicate=False)]:
            if name not in used:
                owner, _, leaf = name.rpartition('.')
                delattr(gm.get_submodule(owner) if owner else gm, leaf)
        gm.recompile()

    def _buffer(self, hint: str, t: torch.Tensor) -> fx.Node:
        """A get_attr node for ``t``, registered as a buffer the first time it is used."""
        name = next((n for n, b in self.gm.named_buffers() if b is t), None)
        if name is None:
            name = hint.replace('.', '_')
            self.gm.register_buffer(name, t)
        return self.gm.graph.get_attr(name)


# --- the layout steps of pass a, traced into the graph -------------------------------

def _rows(x: torch.Tensor, k: int) -> torch.Tensor:
    """linear's input as the contraction's [M, K] rows: every token its own row."""
    return x.reshape(-1, k).to(torch.float32)


def _unrows(y: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    """The contraction's [M, N] back to linear's output shape: x's, with N last."""
    return y.reshape(*x.shape[:-1], n)


def _im2col(x: torch.Tensor, kernel, stride, padding) -> torch.Tensor:
    """conv2d's NCHW input -> [N * OH * OW, kh * kw * Cin] patches, K in (ky, kx, c) order.

    The order must be the one the quantizer lays the conv weight out in;
    otherwise the columns no longer line up with the weight's rows. Batch 1,
    no groups or dilation."""
    (kh, kw), (sh, sw), (ph, pw) = kernel, stride, padding
    x = torch.nn.functional.pad(x.to(torch.float32), (pw, pw, ph, ph))
    n, c, h, w = x.shape
    oh, ow = (h - kh) // sh + 1, (w - kw) // sw + 1
    patches = [x[:, :, ky:ky + sh * (oh - 1) + 1:sh, kx:kx + sw * (ow - 1) + 1:sw]
               for ky in range(kh) for kx in range(kw)]
    return torch.stack(patches, dim=1).permute(0, 3, 4, 1, 2).reshape(n * oh * ow, kh * kw * c)


def _col2im(y: torch.Tensor, x: torch.Tensor, kernel, stride, padding, cout: int) -> torch.Tensor:
    """The contraction's [N * OH * OW, Cout] back to NCHW."""
    (kh, kw), (sh, sw), (ph, pw) = kernel, stride, padding
    n, _, h, w = x.shape
    oh, ow = (h + 2 * ph - kh) // sh + 1, (w + 2 * pw - kw) // sw + 1
    return y.reshape(n, oh, ow, cout).permute(0, 3, 1, 2)


def _token_scale(x: torch.Tensor, qmax: int, eps: float) -> torch.Tensor:
    """A dynamic op's activation scale: [M, K] rows -> [M] float32, one per row (token),
    max(max_k |x[m, k]|, eps) / qmax (schemes.py's dynamic_ops)."""
    return torch.clamp(x.abs().amax(dim=1), min=eps) / qmax


def _quantize_rows(x: torch.Tensor, scale: torch.Tensor, qmax: int) -> torch.Tensor:
    """[M, K] float32 rows with an [M] scale -> [M, K] INT8: quantize_per_tensor's arithmetic
    with a scale per row, clamp(round(x * reciprocal(scale)[:, None]), -qmax, qmax)."""
    inverse = torch.reciprocal(scale)[:, None]
    return torch.clamp(torch.round(x * inverse), -qmax, qmax).to(torch.int8)


def _lookup(ids: torch.Tensor, qweight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """embedding on an INT8 table: the rows, rescaled by their row scale."""
    rows = qweight.index_select(0, ids.reshape(-1)).to(torch.float32)
    out = rows * scale.index_select(0, ids.reshape(-1))[:, None]
    return out.reshape(*ids.shape, qweight.shape[1])


def _kv_heads(node: fx.Node, heads: int) -> fx.Node:
    """repeat_kv's input when ``node`` is its copy of [1, G, S, D] to ``heads`` heads
    (unsqueeze(x, 2) -> expand to [1, G, heads / G, S, D] -> reshape to [1, heads, S, D]),
    else ``node``. Read while rewriting; not traced."""
    if node.target in (aten.reshape.default, aten.view.default):
        expand = node.args[0]
        if isinstance(expand, fx.Node) and expand.target == aten.expand.default:
            unsqueeze = expand.args[0]
            if (isinstance(unsqueeze, fx.Node) and unsqueeze.target == aten.unsqueeze.default
                    and unsqueeze.args[1] == 2):
                source = unsqueeze.args[0]
                _, kv_heads, slots, dim = source.meta['val'].shape
                if (heads % kv_heads == 0
                        and tuple(expand.meta['val'].shape) == (1, kv_heads, heads // kv_heads, slots, dim)
                        and tuple(node.meta['val'].shape) == (1, heads, slots, dim)):
                    return source
    return node


def _per_head_int_mm(a: torch.Tensor, b: torch.Tensor, group: int) -> torch.Tensor:
    """[H, M, K] INT8 times [H / group, K, N] INT8 -> [H, M, N] INT32: one aten._int_mm per
    head h, with b's head h // group, so each is a GEMM of two activations."""
    return torch.stack([torch._int_mm(a[h], b[h // group]) for h in range(a.shape[0])])


def _int8_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None,
                    q_scale: torch.Tensor, k_scale: torch.Tensor, v_scale: torch.Tensor,
                    p_scale: torch.Tensor, scale: float, is_causal: bool, qmax: int) -> torch.Tensor:
    """Attention with Q·Kᵀ and P·V as per-head INT8 GEMMs (the module docstring's attention rule).

    q [1, H, T, D]; k, v [1, G, S, D] with G dividing H; mask additive or boolean, broadcast to
    [1, H, T, S], or None."""
    heads, tokens, dim = q.shape[1], q.shape[2], q.shape[3]
    kv_heads, slots = k.shape[1], k.shape[2]
    group = heads // kv_heads
    qa = QUANTIZE(q[0].reshape(heads * tokens, dim), q_scale, qmax).view(heads, tokens, dim)
    ka = QUANTIZE(k[0].reshape(kv_heads * slots, dim), k_scale, qmax)
    ka = ka.view(kv_heads, slots, dim).transpose(1, 2).contiguous()                     # [G, D, S]
    va = QUANTIZE(v[0].reshape(kv_heads * slots, dim), v_scale, qmax).view(kv_heads, slots, dim)
    acc = _per_head_int_mm(qa, ka, group)                                               # [H, T, S]
    scores = DEQUANTIZE(acc.view(heads * tokens, slots), q_scale, k_scale) * scale
    scores = scores.view(1, heads, tokens, slots)
    if is_causal:
        mask = torch.ones(tokens, slots, dtype=torch.bool).tril()
    if mask is not None:
        scores = scores.masked_fill(~mask, float('-inf')) if mask.dtype == torch.bool else scores + mask
    p = torch.softmax(scores, dim=-1)
    pa = QUANTIZE(p.reshape(heads * tokens, slots), p_scale, qmax).view(heads, tokens, slots)
    acc = _per_head_int_mm(pa, va, group)                                               # [H, T, D]
    out = DEQUANTIZE(acc.view(heads * tokens, dim), p_scale, v_scale)
    return out.view(1, heads, tokens, dim)
