"""w8a8's attention (fx/rewriter.py's attention rule): Q·Kᵀ and P·V as per-head INT8 GEMMs.

A small grouped-query attention, written as SmolLM2's export writes it
(repeat_kv's unsqueeze -> expand -> reshape, an additive mask, then
aten.scaled_dot_product_attention), is quantized, checked against the INT8
arithmetic written out in numpy, and exported: the device takes each product
as a GEMM of two activations, and a package computes the same on the CPU
alone, on the host backend and on libnpu_rt's simulator.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from src.export import pipeline
from src.test.tests.test_export_middle_end import HAVE_TOOLS, code, functions, lower, tool_is_built

HEADS, KV_HEADS, TOKENS, SLOTS, DIM = 4, 2, 2, 8, 16


def gqa():
    """x [TOKENS, 64] -> attention over SLOTS cache slots, 4 query heads on 2 K/V heads."""
    import torch
    from torch import nn

    class Gqa(nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(11)
            self.register_buffer('wq', torch.randn(64, HEADS * DIM, generator=g) * 0.3)
            self.register_buffer('cache_k', torch.randn(1, KV_HEADS, SLOTS, DIM, generator=g))
            self.register_buffer('cache_v', torch.randn(1, KV_HEADS, SLOTS, DIM, generator=g))
            # Slots up to and including each token's position are visible.
            s = torch.arange(SLOTS).view(1, -1)
            t = (torch.arange(TOKENS) + 3).view(-1, 1)
            self.register_buffer('mask', torch.where(s <= t, 0.0, float('-inf')).view(1, 1, TOKENS, SLOTS))

        def forward(self, x):
            q = (x @ self.wq).view(1, TOKENS, HEADS, DIM).transpose(1, 2)        # [1, H, T, D]
            k = self.cache_k + x[:, :DIM].mean() * 0.1                           # depends on x
            v = self.cache_v * (1.0 + x[:, DIM:2 * DIM].mean() * 0.1)
            rep = HEADS // KV_HEADS
            k = k.unsqueeze(2).expand(1, KV_HEADS, rep, SLOTS, DIM).reshape(1, HEADS, SLOTS, DIM)
            v = v.unsqueeze(2).expand(1, KV_HEADS, rep, SLOTS, DIM).reshape(1, HEADS, SLOTS, DIM)
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, self.mask)

    return Gqa().eval()


ATTENTION_FORMS = ('heads', 'enable_gqa', 'is_causal', 'bool_mask')


def attention(form):
    """x [TOKENS, 64] -> attention, one form of the node per ``form``:

    heads       as many K/V heads as query heads, an additive mask
    enable_gqa  2 K/V heads passed as they are, enable_gqa=True
    is_causal   is_causal=True, no mask
    bool_mask   a boolean mask
    dropout     dropout_p=0.1, which w8a8 refuses
    """
    import torch
    from torch import nn

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(21)
            kv = KV_HEADS if form == 'enable_gqa' else HEADS
            self.register_buffer('wq', torch.randn(64, HEADS * DIM, generator=g) * 0.3)
            self.register_buffer('cache_k', torch.randn(1, kv, SLOTS, DIM, generator=g))
            self.register_buffer('cache_v', torch.randn(1, kv, SLOTS, DIM, generator=g))
            visible = torch.arange(SLOTS).view(1, -1) <= (torch.arange(TOKENS) + 3).view(-1, 1)
            self.register_buffer('visible', visible.view(1, 1, TOKENS, SLOTS))

        def forward(self, x):
            q = (x @ self.wq).view(1, TOKENS, HEADS, DIM).transpose(1, 2)
            k = self.cache_k + x[:, :DIM].mean() * 0.1
            v = self.cache_v * (1.0 + x[:, DIM:2 * DIM].mean() * 0.1)
            sdpa = torch.nn.functional.scaled_dot_product_attention
            if form == 'heads':
                return sdpa(q, k, v, torch.where(self.visible, 0.0, float('-inf')))
            if form == 'enable_gqa':
                return sdpa(q, k, v, torch.where(self.visible, 0.0, float('-inf')), enable_gqa=True)
            if form == 'is_causal':
                return sdpa(q, k, v, is_causal=True)
            if form == 'bool_mask':
                return sdpa(q, k, v, self.visible)
            return sdpa(q, k, v, dropout_p=0.1)

    return Attention().eval()


def Two():
    """Two attention layers, ``first`` and ``second``, each its own module."""
    from torch import nn

    class Two(nn.Module):
        def __init__(self):
            super().__init__()
            self.first, self.second = attention('heads'), attention('heads')
            self.second.wq.mul_(3.0)       # so the two layers' Q scales differ

        def forward(self, x):
            return self.second(x) + self.first(x)

    return Two()


def Calls(two, which):
    """A program over ``two`` (held as ``model``, as export_llm holds the model): both layers,
    or the second alone."""
    from torch import nn

    class Calls(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = two

        def forward(self, x):
            return self.model(x) if which == 'both' else self.model.second(x)

    return Calls().eval()


def quantized(net, calibration):
    import torch
    from src.export.frontend.quantization import quantize

    with torch.no_grad():
        programs = {'forward': torch.export.export(net, (calibration[0],), strict=False)}
    return quantize(programs, 'w8a8', {'forward': [(x,) for x in calibration]})['forward']


def calibration_inputs():
    import torch

    g = torch.Generator().manual_seed(12)
    return [torch.randn(TOKENS, 64, generator=g) for _ in range(4)]


def reference(net, x, scales):
    """The INT8 arithmetic of fx/rewriter.py's attention rule in numpy (float32), from the float module's Q, K, V."""
    import torch

    with torch.no_grad():
        q = (x @ net.wq).view(1, TOKENS, HEADS, DIM).transpose(1, 2).numpy()
        k = (net.cache_k + x[:, :DIM].mean() * 0.1).numpy()
        v = (net.cache_v * (1.0 + x[:, DIM:2 * DIM].mean() * 0.1)).numpy()
    sq, sk, sv = scales

    def quant(t, s):
        return np.clip(np.round(t * np.float32(1.0 / s)), -127, 127).astype(np.int32)

    out = np.zeros((1, HEADS, TOKENS, DIM), np.float32)
    for h in range(HEADS):
        g = h // (HEADS // KV_HEADS)
        acc = quant(q[0, h], sq) @ quant(k[0, g], sk).T
        s = acc.astype(np.float32) * np.float32(sq) * np.float32(sk) * np.float32(DIM ** -0.5)
        s = s + net.mask[0, 0].numpy()
        p = np.exp(s - s.max(-1, keepdims=True))
        p = p / p.sum(-1, keepdims=True)
        acc = quant(p, 1 / 127) @ quant(v[0, g], sv)
        out[0, h] = acc.astype(np.float32) * np.float32(1 / 127) * np.float32(sv)
    return out


@unittest.skipUnless(HAVE_TOOLS, 'torch and torch-mlir are required')
class AttentionQuantTest(unittest.TestCase):
    def test_attention_becomes_int8_gemms_on_the_kv_heads(self):
        ep = quantized(gqa(), calibration_inputs())
        targets = [str(n.target) for n in ep.graph.nodes if n.op == 'call_function']
        self.assertNotIn('aten.scaled_dot_product_attention.default', targets)
        # Two GEMMs per query head; Q, K, V and P each quantized once for every head; no
        # repeat_kv copy left.
        self.assertEqual(targets.count('aten._int_mm.default'), 2 * HEADS)
        self.assertEqual(targets.count('quant.quantize_per_tensor.default'), 4)
        self.assertNotIn('aten.expand.default', targets)
        # Q, K, V and P scales for the one layer.
        self.assertEqual(sorted(name for name, _ in ep.module().named_buffers() if name.startswith('attention_')),
                         ['attention_0_key_scale', 'attention_0_p_scale', 'attention_0_query_scale', 'attention_0_value_scale'])

    def test_the_numbers_are_the_int8_arithmetic(self):
        import torch

        net, calibration = gqa(), calibration_inputs()
        ep = quantized(net, calibration)
        module = ep.module()
        scales = [float(getattr(module, f'attention_0_{p}_scale')) for p in ('query', 'key', 'value')]
        x = torch.randn(TOKENS, 64, generator=torch.Generator().manual_seed(13))
        with torch.no_grad():
            got = module(x).numpy()
            exact = net(x).numpy()
        np.testing.assert_allclose(got, reference(net, x, scales), rtol=1e-5, atol=1e-5)
        # INT8 attention stays close to the float one.
        self.assertLess(np.abs(got - exact).max(), 0.1 * np.abs(exact).max())

    def test_every_form_of_the_node_becomes_int8_gemms(self):
        import torch

        x = torch.randn(TOKENS, 64, generator=torch.Generator().manual_seed(15))
        for form in ATTENTION_FORMS:
            with self.subTest(form=form):
                net = attention(form)
                ep = quantized(net, calibration_inputs())
                targets = [str(n.target) for n in ep.graph.nodes if n.op == 'call_function']
                self.assertNotIn('aten.scaled_dot_product_attention.default', targets)
                self.assertEqual(targets.count('aten._int_mm.default'), 2 * HEADS)
                self.assertEqual(targets.count('quant.quantize_per_tensor.default'), 4)
                with torch.no_grad():
                    got, exact = ep.module()(x).numpy(), net(x).numpy()
                self.assertLess(np.abs(got - exact).max(), 0.1 * np.abs(exact).max())

    def test_the_calibrator_sets_every_attention_scale(self):
        # Q, K, V measured, P from its bound (1): all four are the Calibrator's, and the
        # plan carries them as they are; the scheme's quantizer has nothing for attention.
        import torch
        from src.export.frontend.quantization.fx.calibrator import Calibrator
        from src.export.frontend.quantization.fx.quantizer.base import Quantizer
        from src.export.frontend.quantization.fx.quantizer.w8a8 import W8A8QuantizedLayer
        from src.export.frontend.quantization.schemes import W8A8

        calibration = calibration_inputs()
        with torch.no_grad():
            programs = {'forward': torch.export.export(gqa(), (calibration[0],), strict=False)}
        scales = Calibrator(W8A8).run(programs, {'forward': [(x,) for x in calibration]})
        (key, attention), = [(k, v) for k, v in scales.items() if k[0] == 'attention']
        self.assertIsNone(attention.weight_scale)
        self.assertEqual(len(attention.activation_scale), 4)
        self.assertEqual(float(attention.activation_scale[3]), float(torch.tensor([1.0]) / 127))
        plan = Quantizer(W8A8QuantizedLayer(), W8A8['ops'], scales).run(programs)
        self.assertIs(plan[key].activation_scale, attention.activation_scale)
        self.assertFalse(hasattr(W8A8QuantizedLayer, 'attention'))

    def test_dropout_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'dropout'):
            quantized(attention('dropout'), calibration_inputs())

    def test_a_layer_is_keyed_by_the_module_that_calls_it(self):
        # A program that calls only the second of two attention layers gets that layer's
        # scales, calibrated on the program that calls both.
        import torch
        from src.export.frontend.quantization import quantize

        two = Two().eval()
        calibration = calibration_inputs()
        with torch.no_grad():
            programs = {'both': torch.export.export(Calls(two, 'both'), (calibration[0],), strict=False),
                        'second': torch.export.export(Calls(two, 'second'), (calibration[0],), strict=False)}
        out = quantize(programs, 'w8a8', {'both': [(x,) for x in calibration]})
        both, second = out['both'].module(), out['second'].module()
        names = sorted(n for n, _ in second.named_buffers() if n.endswith('_scale') and 'attention' in n)
        self.assertEqual(names, [f'model_second_attention_0_{p}_scale' for p in ('key', 'p', 'query', 'value')])
        for name in names:
            self.assertEqual(float(getattr(second, name)), float(getattr(both, name)))
        self.assertNotEqual(float(both.model_first_attention_0_query_scale), float(both.model_second_attention_0_query_scale))

    @unittest.skipUnless(tool_is_built() and tool_is_built(pipeline.backend_tool())
                         and sys.platform.startswith('linux'), 'the export tools and Linux are required')
    def test_a_package_runs_the_gemms_on_the_device(self):
        import torch
        from src.export.frontend.to_mlir import to_mlir
        from src.runtime.share.loader import ExportedPackage

        net, calibration = gqa(), calibration_inputs()
        ep = quantized(net, calibration)
        x = torch.randn(TOKENS, 64, generator=torch.Generator().manual_seed(14))
        with torch.no_grad():
            eager = ep.module()(x).numpy()
        results = {}
        with tempfile.TemporaryDirectory() as d:
            for name, devices in (('cpu', ('cpu',)), ('npu', ('cpu', 'npu'))):
                work = Path(d) / name
                work.mkdir()
                imported = to_mlir({'forward': ep}, work)
                model = pipeline.middle_end(imported, work / 'out.mlir', emit='linalg', devices=devices)
                if name == 'npu':
                    fns = functions(model.read_text(encoding='utf-8'))
                    declared = [h for n, (h, _) in fns.items() if n.startswith('__delegate_')]
                    self.assertEqual(len(declared), 2 * HEADS, list(fns))
                    self.assertTrue(all(h.count('xi8>') == 2 for h in declared), declared)
                out = Path(d) / f'{name}-pkg'
                pipeline._linux(f"{pipeline.backend_tool()} '{pipeline._linux_path(model)}' "
                                f"--out '{pipeline._linux_path(out)}' --devices {','.join(devices)} "
                                f"--cpus native --keep-ir")
                compiled = json.loads((out / 'compile.json').read_text())
                (out / 'manifest.json').write_text(json.dumps({**compiled, 'format': pipeline.PACKAGE_FORMAT}))
                for host in ((False,) if name == 'cpu' else (True, False)):
                    package = ExportedPackage(out, host=host)
                    got = np.zeros((1, HEADS, TOKENS, DIM), np.float32)
                    package.call('forward', [x.numpy()], [got])
                    package.close()
                    results[(name, host)] = got
                if name == 'npu':
                    cpu = code((out / 'cpu.mlir').read_text())
                    self.assertNotIn('linalg.matmul', cpu)
        for key, got in results.items():
            with self.subTest(run=key):
                np.testing.assert_array_equal(got, results[('cpu', False)])
        np.testing.assert_allclose(results[('cpu', False)], eager, rtol=1e-5, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
