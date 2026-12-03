"""The PyTorch front end: W8A8 numerics, the quantization pass, and the
functional-cache export against transformers' own forward. Skipped where
torch or transformers is not installed."""

import importlib.util
import unittest

import numpy as np

HAVE_TORCH = all(importlib.util.find_spec(m) for m in ('torch', 'transformers'))


EPS = 1e-8   # src/export/frontend/quantization/schemes.py


def reference_weight(w_out_in):
    """The contract's W8: per output channel, scale = max(amax, EPS) / 127, round half even."""
    w = np.asarray(w_out_in, np.float32).T
    scale = (np.maximum(np.abs(w).max(0), EPS) / 127.0).astype(np.float32)
    return np.clip(np.round(w / scale), -127, 127).astype(np.int8), scale


def reference_activation_scale(amax):
    """The contract's A8 scale: static per tensor, max(calibrated amax, EPS) / 127, as [1] float32."""
    return (np.maximum(np.float32(amax), np.float32(EPS)) / np.float32(127)).astype(np.float32).reshape(1)


def reference_token_scale(x):
    """w8a8_dynamic's A8 scale: per row (token), max(max_k |x[m, k]|, EPS) / 127, as [M] float32."""
    return (np.maximum(np.abs(x).max(1), np.float32(EPS)) / np.float32(127)).astype(np.float32)


def reference_activations(x, scale):
    """The contract's A8: q = clamp(round(x * (1 / scale)), -127, 127), round half even, zero point 0."""
    inverse = (np.float32(1) / scale).astype(np.float32)
    return np.clip(np.round(x * inverse), -127, 127).astype(np.int8)


@unittest.skipUnless(HAVE_TORCH, 'torch and transformers are required')
class W8A8NumericsTest(unittest.TestCase):
    def test_weights_match_the_numeric_contract_bit_for_bit(self):
        # The Calibrator's per-channel scale, then the layer's rounding with it:
        # linear writes the rounding out, embedding shares _round. All must be the contract's.
        import torch
        from src.export.frontend.quantization.fx.calibrator import Calibrator
        from src.export.frontend.quantization.fx.quantizer.w8a8 import W8A8QuantizedLayer
        from src.export.frontend.quantization.fx.utils.share import Scales
        from src.export.frontend.quantization.schemes import W8A8

        layer = W8A8QuantizedLayer()
        w = np.random.default_rng(0).normal(size=(48, 64)).astype(np.float32)
        rq, rs = reference_weight(w)
        scale = Calibrator(W8A8).weight_scale(torch.from_numpy(w))
        np.testing.assert_array_equal(scale.numpy(), rs)
        q, s, _ = layer.linear(torch.from_numpy(w), Scales(scale, torch.ones(1))).tensors()
        np.testing.assert_array_equal(q.numpy(), rq)
        np.testing.assert_array_equal(s.numpy(), rs)
        q, s = layer.embedding(torch.from_numpy(w), Scales(scale)).tensors()     # per row of the [V, H] table
        np.testing.assert_array_equal(q.numpy(), rq.T)
        np.testing.assert_array_equal(s.numpy(), rs)
        # A convolution's per-channel scale is over every dim but Cout.
        c = np.random.default_rng(3).normal(size=(6, 4, 3, 3)).astype(np.float32)
        expected = (np.maximum(np.abs(c).reshape(6, -1).max(1), EPS) / 127.0).astype(np.float32)
        np.testing.assert_array_equal(Calibrator(W8A8).weight_scale(torch.from_numpy(c)).numpy(), expected)

    def test_activations_match_the_numeric_contract_bit_for_bit(self):
        import torch
        from src.export.frontend.quantization.fx import custom_ops
        from src.export.frontend.quantization.fx.calibrator import Calibrator
        from src.export.frontend.quantization.schemes import W8A8

        activation_scale = Calibrator(W8A8).activation_scale

        x = (np.random.default_rng(1).normal(size=(5, 64)) * 3).astype(np.float32)
        # A calibrated amax below the input's own: the largest values saturate.
        amax = float(np.abs(x).max()) * 0.75
        s = activation_scale(amax)
        np.testing.assert_array_equal(s.numpy(), reference_activation_scale(amax))
        q = custom_ops.quantize_per_tensor(torch.from_numpy(x), s, 127)
        np.testing.assert_array_equal(q.numpy(), reference_activations(x, s.numpy()))
        self.assertEqual(int(q.abs().max()), 127)
        # An all-zero calibration takes the EPS scale instead of dividing by zero.
        np.testing.assert_array_equal(activation_scale(0.0).numpy(), reference_activation_scale(0.0))

    def test_custom_ops_are_their_aten_arithmetic_bit_for_bit(self):
        # quant.quantize_per_tensor and quant.dequantize against the ATen
        # expressions DecomposeQuantOps expands them into.
        import torch
        from src.export.frontend.quantization.fx import custom_ops as ops

        rng = np.random.default_rng(6)
        x = torch.from_numpy((rng.normal(size=(7, 40)) * 5).astype(np.float32))
        scale = torch.tensor([0.03], dtype=torch.float32)
        q = ops.quantize_per_tensor(x, scale, 127)
        expected = torch.clamp(torch.round(x * (1.0 / scale)), -127, 127).to(torch.int8)
        self.assertEqual(q.dtype, torch.int8)
        self.assertTrue(torch.equal(q, expected))

        acc = torch.from_numpy(rng.integers(-2**20, 2**20, size=(7, 9)).astype(np.int32))
        w_scale = torch.from_numpy(rng.uniform(1e-4, 1e-1, size=9).astype(np.float32))
        for x_scale in (scale, torch.from_numpy(rng.uniform(1e-3, 1e-1, size=7).astype(np.float32))):
            with self.subTest(x_scale=tuple(x_scale.shape)):
                y = ops.dequantize(acc, x_scale, w_scale)
                self.assertTrue(torch.equal(y, acc.to(torch.float32) * x_scale[:, None] * w_scale[None, :]))

        # The dynamic pair: dynamic_compute_token_scale's [M] scale, then quantize_per_token with it.
        x[3] *= 300
        s = ops.dynamic_compute_token_scale(x, 127, 1e-8)
        self.assertEqual(tuple(s.shape), (7,))
        self.assertTrue(torch.equal(s, torch.clamp(torch.amax(torch.abs(x), dim=1), min=1e-8) / 127))
        np.testing.assert_array_equal(s.numpy(), reference_token_scale(x.numpy()))
        q = ops.quantize_per_token(x, s, 127)
        expected = torch.clamp(torch.round(x * torch.unsqueeze(torch.reciprocal(s), 1)), -127, 127)
        self.assertTrue(torch.equal(q, expected.to(torch.int8)))
        self.assertEqual(int(q.abs().amax(dim=1).min()), 127)      # every row reaches its own qmax
        zero_rows = ops.dynamic_compute_token_scale(torch.zeros(2, 4), 127, EPS)     # EPS, not 0 / 127
        np.testing.assert_array_equal(zero_rows.numpy(),
                                      reference_token_scale(np.zeros((2, 4), np.float32)))

    def test_linear_is_the_int8_contraction_rescaled(self):
        # The whole stage on one bias-free Linear, calibrated on its own input:
        # the INT8 contraction of the reference weight and activations, rescaled.
        import torch
        from src.export.frontend.quantization import quantize

        rng = np.random.default_rng(2)
        w = rng.normal(size=(32, 64)).astype(np.float32)
        x = torch.from_numpy(rng.normal(size=(3, 64)).astype(np.float32))
        net = torch.nn.Linear(64, 32, bias=False).eval()
        with torch.no_grad():
            net.weight.copy_(torch.from_numpy(w))
            ep = quantize({'forward': torch.export.export(net, (x,), strict=False)}, 'w8a8',
                          {'forward': [(x,)]})['forward']
            y = ep.module()(x).numpy()
        xs = reference_activation_scale(float(x.abs().max()))
        wq, ws = reference_weight(w)
        acc = reference_activations(x.numpy(), xs).astype(np.int32) @ wq.astype(np.int32)
        np.testing.assert_allclose(y, acc.astype(np.float32) * xs * ws[None, :], rtol=1e-6, atol=1e-6)

    def test_convolution_is_the_contraction_of_its_patches(self):
        import torch
        from src.export.frontend.quantization import quantize

        torch.manual_seed(4)
        conv = torch.nn.Conv2d(5, 7, 3, stride=2, padding=1).eval()
        x = torch.randn(1, 5, 9, 11)
        with torch.no_grad():
            ep = quantize({'forward': torch.export.export(conv, (x,), strict=False)}, 'w8a8',
                          {'forward': [(x,)]})['forward']
            y = ep.module()(x)
            expected = conv(x)
        self.assertEqual(tuple(y.shape), tuple(expected.shape))
        # The W8A8 result stays within quantization error of the float convolution.
        torch.testing.assert_close(y, expected, rtol=0.05, atol=0.05)

    def test_batchnorm_stays_after_quantization(self):
        import torch
        from src.export.frontend.quantization import quantize

        torch.manual_seed(5)
        net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.BatchNorm2d(4),
                                  torch.nn.ReLU(), torch.nn.Flatten(), torch.nn.Linear(4 * 6 * 6, 10)).eval()
        net[1].running_mean.uniform_(-1, 1)
        net[1].running_var.uniform_(0.5, 2)
        x = torch.randn(1, 3, 6, 6)
        with torch.no_grad():
            expected = net(x)
            ep = quantize({'forward': torch.export.export(net, (x,), strict=False)}, 'w8a8',
                          {'forward': [(x,)]})['forward']
            got = ep.module()(x)
        self.assertEqual(targets(ep)['aten.batch_norm.default'], 1)
        torch.testing.assert_close(got, expected, rtol=0.1, atol=0.1)


def call_targets(ep):
    """The targets of ``ep``'s call_function nodes in order, without metadata asserts."""
    return [str(n.target) for n in ep.graph.nodes
            if n.op == 'call_function' and str(n.target) != 'aten._assert_tensor_metadata.default']


@unittest.skipUnless(HAVE_TORCH, 'torch and transformers are required')
class QuantizerContractTest(unittest.TestCase):
    def test_a_scheme_needs_a_method_for_each_of_its_ops(self):
        import torch
        from src.export.frontend.quantization.fx.quantizer.base import QuantizedLayer, Quantizer
        from src.export.frontend.quantization.fx.quantizer.w8a8 import W8A8QuantizedLayer

        from src.export.frontend.quantization.fx.utils.share import Scales

        base, scales = QuantizedLayer(), Scales(torch.ones(2))
        for call in (lambda: base.linear(torch.ones(2, 2), scales),
                     lambda: base.conv2d(torch.ones(2, 1, 1, 1), scales),
                     lambda: base.embedding(torch.ones(2, 2), scales)):
            with self.assertRaises(NotImplementedError):
                call()

        class OnlyLinear(QuantizedLayer):
            def linear(self, weight, scales):
                raise AssertionError('not called')

        Quantizer(OnlyLinear(), ('linear',), {})
        with self.assertRaisesRegex(ValueError, "op\\(s\\) \\['embedding'\\]"):
            Quantizer(OnlyLinear(), ('linear', 'embedding'), {})
        Quantizer(W8A8QuantizedLayer(), ('linear', 'conv2d', 'embedding'), {})

    def test_the_calibrator_refuses_a_granularity_it_does_not_compute(self):
        from src.export.frontend.quantization.fx.calibrator import Calibrator
        from src.export.frontend.quantization.schemes import W8A8

        for field, value in (('weight_granularity', 'per_group'), ('activation_granularity', 'per_token')):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'not implemented'):
                Calibrator(dict(W8A8, **{field: value}))

    def test_calibrated_ops_must_be_among_the_ops(self):
        from unittest import mock

        import torch
        from src.export.frontend.quantization import quantize
        from src.export.frontend.quantization.schemes import SCHEMES

        net = torch.nn.Linear(4, 2).eval()
        with torch.no_grad():
            programs = {'forward': torch.export.export(net, (torch.zeros(1, 4),), strict=False)}
        with mock.patch.dict(SCHEMES['w8a8'], ops=('linear',), calibrated_ops=('linear', 'conv2d')), \
                self.assertRaisesRegex(ValueError, 'calibrated_ops'):
            quantize(programs, 'w8a8', {'forward': [(torch.ones(1, 4),)]})


@unittest.skipUnless(HAVE_TORCH, 'torch and transformers are required')
class RewriterPassesTest(unittest.TestCase):
    def test_insert_qdq_op_then_mismatch_type_handler(self):
        # After pass b every selected op sits between a quantize and a dequantize
        # and reads the INT8 weight; after pass a no aten.linear or aten.conv2d is
        # left, each contraction being an aten._int_mm between the same two ops.
        import torch
        from src.export.frontend.quantization.fx.calibrator import Calibrator
        from src.export.frontend.quantization.fx.quantizer.base import Quantizer
        from src.export.frontend.quantization.fx.quantizer.w8a8 import W8A8QuantizedLayer
        from src.export.frontend.quantization.fx.rewriter import DEQUANTIZE, QUANTIZE, Rewriter
        from src.export.frontend.quantization.schemes import W8A8

        torch.manual_seed(8)
        net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.Flatten(),
                                  torch.nn.Linear(4 * 6 * 6, 10)).eval()
        x = torch.randn(1, 3, 6, 6)
        with torch.no_grad():
            programs = {'forward': torch.export.export(net, (x,), strict=False)}
        scales = Calibrator(W8A8).run(programs, {'forward': [(x,)]})
        plan = Quantizer(W8A8QuantizedLayer(), W8A8['ops'], scales).run(programs)
        rewriter = Rewriter(W8A8['ops'], plan, W8A8['activation_qmax'])
        rewriter.gm = programs['forward'].module()
        aten = torch.ops.aten

        rewriter.insert_qdq_op()
        ops = [n for n in rewriter.gm.graph.nodes if n.target in (aten.linear.default, aten.conv2d.default)]
        self.assertEqual(len(ops), 2)
        for op in ops:
            with self.subTest(op=str(op.target)):
                self.assertIs(op.args[0].target, QUANTIZE)
                self.assertEqual([u.target for u in op.users], [DEQUANTIZE])
                self.assertEqual(getattr(rewriter.gm, op.args[1].target).dtype, torch.int8)

        rewriter.mismatch_type_handler()
        targets = [n.target for n in rewriter.gm.graph.nodes]
        self.assertNotIn(aten.linear.default, targets)
        self.assertNotIn(aten.conv2d.default, targets)
        products = [n for n in rewriter.gm.graph.nodes if n.target is torch._int_mm]
        self.assertEqual(len(products), 2)
        for product in products:
            self.assertIs(product.args[0].target, QUANTIZE)
            self.assertEqual([u.target for u in product.users], [DEQUANTIZE])


@unittest.skipUnless(HAVE_TORCH, 'torch and transformers are required')
class QuantizedGraphTest(unittest.TestCase):
    def quantized_linear(self):
        import torch
        from src.export.frontend.quantization import quantize

        torch.manual_seed(7)
        net = torch.nn.Linear(16, 8).eval()
        x = torch.randn(2, 3, 16)
        calibration = [(torch.randn(2, 3, 16) * 2,), (torch.randn(2, 3, 16),)]
        with torch.no_grad():
            ep = quantize({'forward': torch.export.export(net, (x,), strict=False)}, 'w8a8',
                          {'forward': calibration})['forward']
        return net, x, calibration, ep

    def test_a_quantized_linear_is_four_nodes(self):
        # quantize_per_tensor -> _int_mm -> dequantize -> + bias, between the
        # reshapes that make the contraction rank 2; still so after
        # run_decompositions, which to_mlir applies.
        import torch

        net, x, calibration, ep = self.quantized_linear()
        self.assertEqual(call_targets(ep.run_decompositions()),
                         ['aten.view.default', 'quant.quantize_per_tensor.default', 'aten._int_mm.default',
                          'quant.dequantize.default', 'aten.add.Tensor', 'aten.view.default'])
        self.assertFalse([n for n, t in ep.state_dict.items() if t.dtype == torch.float32 and t.dim() == 2])

    def test_the_graph_is_the_reference_with_the_calibrated_scale(self):
        # The activation scale is the largest |input| over every calibration
        # input, and the graph computes the contract's arithmetic bit for bit.
        import torch

        net, x, calibration, ep = self.quantized_linear()
        amax = max(float(args[0].abs().max()) for args in calibration)
        xs = reference_activation_scale(amax)
        scales = [t for t in ep.state_dict.values() if t.dtype == torch.float32 and tuple(t.shape) == (1,)]
        self.assertEqual(len(scales), 1)
        np.testing.assert_array_equal(scales[0].numpy(), xs)
        wq, ws = reference_weight(net.weight.detach().numpy())
        acc = reference_activations(x.reshape(-1, 16).numpy(), xs).astype(np.int32) @ wq.astype(np.int32)
        expected = (torch.from_numpy(acc).to(torch.float32) * torch.from_numpy(xs)[:, None] *
                    torch.from_numpy(ws)[None, :] + net.bias).reshape(2, 3, 8)
        with torch.no_grad():
            self.assertTrue(torch.equal(ep.module()(x), expected))

    def test_a_layer_without_calibration_is_refused(self):
        import torch
        from src.export.frontend.quantization import quantize

        net = torch.nn.Linear(16, 8).eval()
        with torch.no_grad(), self.assertRaisesRegex(ValueError, 'calibration'):
            quantize({'forward': torch.export.export(net, (torch.zeros(1, 16),), strict=False)}, 'w8a8')


class LoweringLimitTest(unittest.TestCase):
    @unittest.skipUnless(HAVE_TORCH, 'torch is required')
    def test_a_grouped_convolution_is_refused_by_the_rewriter(self):
        import torch
        from src.export.frontend.quantization import quantize

        net = torch.nn.Conv2d(4, 4, 3, groups=2).eval()
        x = torch.randn(1, 4, 6, 6)
        with torch.no_grad():
            programs = {'forward': torch.export.export(net, (x,), strict=False)}
        with self.assertRaisesRegex(ValueError, 'ungrouped'):
            quantize(programs, 'w8a8', {'forward': [(x,)]})


def targets(ep):
    """op name -> how many call_function nodes of ``ep`` call it."""
    import collections

    return collections.Counter(str(n.target) for n in ep.graph.nodes if n.op == 'call_function')


def tiny_llama():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                      tie_word_embeddings=True)
    return LlamaForCausalLM(cfg).eval().requires_grad_(False)


@unittest.skipUnless(HAVE_TORCH, 'torch and transformers are required')
class QuantizationPassTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from src.export.frontend.export_graph import export_llm
        from src.export.frontend.quantization import quantize

        cls.model = tiny_llama()
        cls.float_programs, spec = export_llm(cls.model, 32, 4)
        # Prefill alone is calibrated; decode reuses each layer's scale.
        tokens = torch.randint(0, 128, (3, 1, 4), generator=torch.Generator().manual_seed(8))
        calibration = [(t, torch.tensor([4 * i]), torch.tensor([3]), *spec.zeros()) for i, t in enumerate(tokens)]
        cls.programs = quantize(cls.float_programs, 'w8a8', {'prefill': calibration})

    def test_every_contraction_is_rewritten(self):
        # 2 layers x 7 projections + lm_head; the embedding becomes an INT8 lookup. Each
        # layer's attention: Q·Kᵀ and P·V per head (2 x 4 GEMMs), Q, K, V and P quantized
        # once, the two products dequantized once.
        linear, attention = 15, 2
        for name, ep in self.programs.items():
            with self.subTest(program=name):
                ops = targets(ep)
                self.assertNotIn('aten.linear.default', ops)
                self.assertNotIn('aten.embedding.default', ops)
                self.assertNotIn('aten.scaled_dot_product_attention.default', ops)
                self.assertEqual(ops['aten._int_mm.default'], linear + attention * 2 * 4)
                self.assertEqual(ops['quant.quantize_per_tensor.default'], linear + attention * 4)
                self.assertEqual(ops['quant.dequantize.default'], linear + attention * 2)
                # The activation quantization is inside the custom ops, not spelled out in ATen.
                self.assertNotIn('aten.round.default', ops)

    def test_no_float_weight_is_left(self):
        import torch

        for name, ep in self.programs.items():
            with self.subTest(program=name):
                self.assertFalse([n for n, t in ep.state_dict.items() if t.dtype == torch.float32 and t.dim() == 2])

    def test_decode_reads_the_scales_prefill_calibrated(self):
        # Every activation scale is one [1] tensor that both programs read: one per linear
        # layer, and Q, K, V and P's per attention layer.
        import torch

        scales = {k: [t for t in self.programs[k].state_dict.values()
                      if t.dtype == torch.float32 and tuple(t.shape) == (1,)] for k in ('decode', 'prefill')}
        self.assertEqual(len(scales['prefill']), 15 + 2 * 4)
        self.assertEqual(sorted(id(t) for t in scales['decode']), sorted(id(t) for t in scales['prefill']))

    def test_programs_share_each_quantized_weight(self):
        decode, prefill = (self.programs[k].state_dict for k in ('decode', 'prefill'))
        self.assertTrue(decode)
        for name, t in decode.items():
            with self.subTest(weight=name):
                self.assertTrue(any(t is u for u in prefill.values()))

    def test_the_float_programs_are_left_alone(self):
        self.assertEqual(targets(self.float_programs['decode'])['aten.linear.default'], 15)

    def test_quantized_logits_stay_near_the_float_ones(self):
        import torch
        from src.export.frontend.export_graph.export import cache_spec

        spec = cache_spec(self.model, 32)
        args = (torch.tensor([[5]]), torch.tensor([0]), *spec.zeros())
        with torch.no_grad():
            expected = self.float_programs['decode'].module()(*args)[0]
            got = self.programs['decode'].module()(*args)[0]
        torch.testing.assert_close(got, expected, rtol=0.1, atol=0.1)

    def test_unknown_scheme_is_refused(self):
        from src.export.frontend.quantization import quantize

        with self.assertRaises(ValueError):
            quantize(self.float_programs, 'w4a4')


@unittest.skipUnless(HAVE_TORCH, 'torch and transformers are required')
class DynamicQuantizationTest(unittest.TestCase):
    """w8a8_dynamic (#244): linear and conv2d inputs quantized per token at run time."""

    def quantized(self, net, x):
        import torch
        from src.export.frontend.quantization import quantize

        with torch.no_grad():
            return quantize({'forward': torch.export.export(net, (x,), strict=False)}, 'w8a8_dynamic')['forward']

    def test_a_dynamic_linear_is_the_reference_with_a_scale_per_token(self):
        # No calibration, no activation scale constant; the graph computes the per-row
        # scale and the contract's arithmetic with it, bit for bit.
        import torch

        torch.manual_seed(7)
        net = torch.nn.Linear(16, 8).eval()
        x = torch.randn(2, 3, 16)
        x[1, 2] *= 50                                         # one outlier token
        ep = self.quantized(net, x)
        self.assertFalse([n for n, t in ep.state_dict.items() if t.dtype == torch.float32 and t.dim() < 2
                          and t.numel() == 1])
        self.assertEqual(call_targets(ep.run_decompositions()),
                         ['aten.view.default', 'quant.dynamic_compute_token_scale.default',
                          'quant.quantize_per_token.default', 'aten._int_mm.default', 'quant.dequantize.default', 'aten.add.Tensor',
                          'aten.view.default'])

        rows = x.reshape(-1, 16).numpy()
        xs = reference_token_scale(rows)
        wq, ws = reference_weight(net.weight.detach().numpy())
        inverse = torch.reciprocal(torch.from_numpy(xs)).numpy()[:, None]
        xq = np.clip(np.round(rows * inverse), -127, 127).astype(np.int32)
        acc = xq @ wq.astype(np.int32)
        expected = (torch.from_numpy(acc).to(torch.float32) * torch.from_numpy(xs)[:, None] *
                    torch.from_numpy(ws)[None, :] + net.bias).reshape(2, 3, 8)
        with torch.no_grad():
            self.assertTrue(torch.equal(ep.module()(x), expected))

    def test_an_outlier_token_leaves_the_other_tokens_alone(self):
        # Each token's result is the one it gets on its own; under w8a8's one static
        # scale, the outlier would set every token's step.
        import torch

        torch.manual_seed(3)
        net = torch.nn.Linear(32, 16).eval()
        x = torch.randn(1, 4, 32)
        x[0, 1] *= 1000
        with torch.no_grad():
            together = self.quantized(net, x).module()(x)
            for t in range(4):
                alone = self.quantized(net, x[:, t:t + 1]).module()(x[:, t:t + 1])
                self.assertTrue(torch.equal(together[:, t], alone[:, 0]))
            ordinary = x[0, [0, 2, 3]]
            torch.testing.assert_close(together[0, [0, 2, 3]], net(ordinary), rtol=0.05, atol=0.05)

    def test_a_dynamic_convolution_quantizes_each_patch_row(self):
        import torch

        torch.manual_seed(5)
        net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU()).eval()
        x = torch.randn(1, 3, 6, 6)
        ep = self.quantized(net, x)
        ops = call_targets(ep)
        self.assertNotIn('quant.quantize_per_tensor.default', ops)
        self.assertEqual(ops.count('quant.quantize_per_token.default'), 1)
        with torch.no_grad():
            torch.testing.assert_close(ep.module()(x), net(x), rtol=0.05, atol=0.05)

    def test_dynamic_ops_must_be_among_the_ops_and_not_calibrated(self):
        from unittest import mock

        import torch
        from src.export.frontend.quantization import quantize
        from src.export.frontend.quantization.schemes import SCHEMES

        net = torch.nn.Linear(4, 2).eval()
        with torch.no_grad():
            programs = {'forward': torch.export.export(net, (torch.zeros(1, 4),), strict=False)}
        for patch in (dict(dynamic_ops=('linear', 'conv2d'), calibrated_ops=('linear', 'attention')),
                      dict(dynamic_ops=('linear',), ops=('conv2d',), calibrated_ops=())):
            with (self.subTest(patch=patch), mock.patch.dict(SCHEMES['w8a8_dynamic'], **patch),
                  self.assertRaisesRegex(ValueError, 'dynamic_ops')):
                quantize(programs, 'w8a8_dynamic')
        with (mock.patch.dict(SCHEMES['w8a8_dynamic'], dynamic_ops=('embedding',)),
              self.assertRaisesRegex(ValueError, 'per token')):
            quantize(programs, 'w8a8_dynamic')

    def test_an_llm_quantizes_its_linears_per_token_and_attention_as_w8a8(self):
        # 15 linears dynamic (no [1] scale), attention's Q, K, V and P static as in w8a8,
        # calibrated on prefill only; decode stays near float.
        import torch
        from src.export.frontend.export_graph import export_llm
        from src.export.frontend.export_graph.export import cache_spec
        from src.export.frontend.quantization import quantize

        model = tiny_llama()
        float_programs, spec = export_llm(model, 32, 4)
        tokens = torch.randint(0, 128, (3, 1, 4), generator=torch.Generator().manual_seed(8))
        calibration = [(t, torch.tensor([4 * i]), torch.tensor([3]), *spec.zeros()) for i, t in enumerate(tokens)]
        programs = quantize(float_programs, 'w8a8_dynamic', {'prefill': calibration})
        for name, ep in programs.items():
            with self.subTest(program=name):
                ops = targets(ep)
                self.assertEqual(ops['aten._int_mm.default'], 15 + 2 * 2 * 4)
                self.assertEqual(ops['quant.quantize_per_tensor.default'], 2 * 4)
                self.assertEqual(ops['quant.dynamic_compute_token_scale.default'], 15)
                self.assertEqual(ops['quant.quantize_per_token.default'], 15)
                self.assertEqual(ops['quant.dequantize.default'], 15 + 2 * 2)
                self.assertNotIn('aten.round.default', ops)
                scales = [t for t in ep.state_dict.values() if t.dtype == torch.float32 and tuple(t.shape) == (1,)]
                self.assertEqual(len(scales), 2 * 4)
        args = (torch.tensor([[5]]), torch.tensor([0]), *cache_spec(model, 32).zeros())
        with torch.no_grad():
            expected = float_programs['decode'].module()(*args)[0]
            got = programs['decode'].module()(*args)[0]
        torch.testing.assert_close(got, expected, rtol=0.1, atol=0.1)


@unittest.skipUnless(HAVE_TORCH, 'torch and transformers are required')
class FunctionalCacheTest(unittest.TestCase):
    def test_chunked_prefill_and_decode_match_the_full_forward(self):
        import torch
        from src.export.frontend.export_graph.export import Step, cache_spec

        model = tiny_llama()
        ids = torch.randint(3, 120, (21,), generator=torch.Generator().manual_seed(3)).tolist()
        spec = cache_spec(model, 32)
        prefill, decode = Step(model, spec, True), Step(model, spec, False)
        kv, pos, chunk = spec.zeros(), 0, 8
        for start in range(0, 20, chunk):
            part = ids[start:min(start + chunk, 20)]
            out = prefill(torch.tensor([part + [0] * (chunk - len(part))]), torch.tensor([pos]),
                          torch.tensor([len(part) - 1]), *kv)
            logits, kv = out[0][0, -1], list(out[1:])
            pos += len(part)
        expected = model(torch.tensor([ids[:20]])).logits[0, -1]
        torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-4)
        out = decode(torch.tensor([[ids[20]]]), torch.tensor([pos]), *kv)
        torch.testing.assert_close(out[0][0, -1], model(torch.tensor([ids])).logits[0, -1], rtol=1e-4, atol=1e-4)


if __name__ == '__main__':
    unittest.main()
