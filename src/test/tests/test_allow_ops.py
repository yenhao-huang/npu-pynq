"""The config's allow_ops: which of an NPU's ops it runs. What it leaves out is not quantized, so
the middle end's claim rule does not take it and the CPU runs it in float.

    src/vendors/<npu>/spec/quant.py     OPS: the kinds the NPU runs
    src/export/pipeline.py              allowed_ops (checks the config), quantized_nodes (keep)
    src/export/frontend/quantization/   quantize(..., keep)
"""
import importlib.util
import unittest

HAVE_TORCH = importlib.util.find_spec('torch') is not None


def call_targets(ep):
    return [str(n.target) for n in ep.graph.nodes
            if n.op == 'call_function' and str(n.target) != 'aten._assert_tensor_metadata.default']


def conv_net():
    """conv -> relu -> flatten -> linear, as modules named conv and head."""
    import torch

    torch.manual_seed(5)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
            self.head = torch.nn.Linear(4 * 6 * 6, 10)

        def forward(self, x):
            return self.head(torch.relu(self.conv(x)).flatten(1))
    return Net().eval(), torch.randn(1, 3, 6, 6)


def two_blocks():
    """blocks.0.fc and blocks.1.fc, then head: three linears at known module paths."""
    import torch

    torch.manual_seed(7)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(8, 8)

        def forward(self, x):
            return torch.relu(self.fc(x))

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(), Block()])
            self.head = torch.nn.Linear(8, 4)

        def forward(self, x):
            for b in self.blocks:
                x = b(x)
            return self.head(x)
    return Net().eval(), torch.randn(2, 8)


def config(devices, allow_ops=None):
    out = {'devices': devices}
    if allow_ops is not None:
        out['allow_ops'] = allow_ops
    return out


class AllowedOpsTest(unittest.TestCase):
    def test_every_npu_runs_the_kinds_its_spec_names(self):
        from src.common.ops import KINDS
        from src.export.pipeline import _device_quant

        for device, quant in _device_quant().items():
            with self.subTest(device=device):
                self.assertEqual(set(quant.OPS), {'linear', 'conv2d', 'attention'})
                self.assertLessEqual(set(quant.OPS), set(KINDS))

    def test_a_device_without_an_entry_runs_all_it_can(self):
        from src.export.pipeline import allowed_ops

        got = allowed_ops(config(['cpu', 'npu'], {}))
        self.assertEqual(got['npu'].ops, {'linear', 'conv2d', 'attention'})
        self.assertEqual(got['npu'].exclude, ())
        self.assertEqual(allowed_ops(config(['cpu'])), {})

    def test_a_bad_allow_ops_is_refused(self):
        from src.export.pipeline import allowed_ops

        bad = {
            'a device not in devices': (['cpu', 'npu'], {'risc_v_npu': {}}),
            'cpu': (['cpu', 'npu'], {'cpu': {}}),
            'an unknown kind': (['cpu', 'npu'], {'npu': {'ops': ['softmax']}}),
            'a kind the device does not run': (['cpu', 'npu'], {'npu': {'ops': ['embedding']}}),
            'an unknown key': (['cpu', 'npu'], {'npu': {'include': ['linear']}}),
            'ops as a string': (['cpu', 'npu'], {'npu': {'ops': 'linear'}}),
            'exclude as a string': (['cpu', 'npu'], {'npu': {'exclude': 'lm_head'}}),
            'not a mapping': (['cpu', 'npu'], ['npu']),
            'a cpu-only config': (['cpu'], {'npu': {}}),
        }
        for name, (devices, allow_ops) in bad.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                allowed_ops(config(devices, allow_ops))
        allowed_ops(config(['cpu', 'npu'], {'npu': {'ops': ['linear', 'attention'], 'exclude': ['lm_head']}}))

    def test_without_allow_ops_nothing_is_filtered(self):
        from src.export.pipeline import quantized_nodes

        self.assertIsNone(quantized_nodes(config(['cpu', 'npu'])))
        self.assertIsNone(quantized_nodes(config(['cpu'])))


@unittest.skipUnless(HAVE_TORCH, 'torch is required')
class QuantizedNodesTest(unittest.TestCase):
    def kept(self, net, x, allow_ops, devices=('cpu', 'npu'), wrap=False):
        """module path of each linear -> whether it is quantized."""
        import torch
        from src.common.ops import kind_of, module_path
        from src.export.frontend.export_graph import MODEL_ROOT
        from src.export.pipeline import quantized_nodes

        if wrap:   # as export_graph's Step and Classify hold the model
            wrapper = torch.nn.Module()
            setattr(wrapper, MODEL_ROOT, net)
            wrapper.forward = lambda t: getattr(wrapper, MODEL_ROOT)(t)
            net = wrapper
        gm = torch.export.export(net, (x,), strict=False).module()
        keep = quantized_nodes(config(list(devices), allow_ops))
        return {module_path(n): keep(n) for n in gm.graph.nodes if kind_of(n) == 'linear'}

    def test_ops_narrows_the_kinds(self):
        import torch
        from src.export.pipeline import quantized_nodes

        net, x = conv_net()
        gm = torch.export.export(net, (x,), strict=False).module()
        keep = quantized_nodes(config(['cpu', 'npu'], {'npu': {'ops': ['conv2d']}}))
        got = {str(n.target): keep(n) for n in gm.graph.nodes if n.op == 'call_function'}
        self.assertTrue(got['aten.conv2d.default'])
        self.assertFalse(got['aten.linear.default'])

    def test_exclude_matches_a_module_or_its_ancestors(self):
        net, x = two_blocks()
        cases = {
            'head': {'blocks.0.fc': True, 'blocks.1.fc': True, 'head': False},
            'blocks.0': {'blocks.0.fc': False, 'blocks.1.fc': True, 'head': True},
            'blocks.*.fc': {'blocks.0.fc': False, 'blocks.1.fc': False, 'head': True},
            'blocks': {'blocks.0.fc': False, 'blocks.1.fc': False, 'head': True},
            'bl': {'blocks.0.fc': True, 'blocks.1.fc': True, 'head': True},   # not a prefix match
        }
        for pattern, expected in cases.items():
            with self.subTest(exclude=pattern):
                self.assertEqual(self.kept(net, x, {'npu': {'exclude': [pattern]}}), expected)

    def test_exclude_reads_paths_in_the_model_as_loaded(self):
        # export_graph holds the model under MODEL_ROOT; "head" matches the graph's "model.head".
        net, x = two_blocks()
        got = self.kept(net, x, {'npu': {'exclude': ['head']}}, wrap=True)
        self.assertEqual(got, {'model.blocks.0.fc': True, 'model.blocks.1.fc': True, 'model.head': False})

    def test_another_npu_may_still_take_an_excluded_node(self):
        net, x = two_blocks()
        got = self.kept(net, x, {'npu': {'exclude': ['head']}}, devices=('cpu', 'npu', 'risc_v_npu'))
        self.assertTrue(got['head'])


@unittest.skipUnless(HAVE_TORCH, 'torch is required')
class AllowOpsQuantizationTest(unittest.TestCase):
    def quantized(self, devices, allow_ops=None):
        import torch
        from src.export.frontend.quantization import quantize
        from src.export.pipeline import quantized_nodes

        net, x = conv_net()
        with torch.no_grad():
            expected = net(x)
            programs = {'forward': torch.export.export(net, (x,), strict=False)}
            keep = quantized_nodes(config(devices, allow_ops))
            ep = quantize(programs, 'w8a8', {'forward': [(x,)]}, keep)['forward']
            return ep, ep.module()(x), expected

    def test_without_allow_ops_every_op_is_quantized(self):
        import torch

        for devices in (['cpu'], ['cpu', 'npu']):
            with self.subTest(devices=devices):
                ep, got, expected = self.quantized(devices)
                self.assertEqual(call_targets(ep).count('aten._int_mm.default'), 2)   # conv and linear
                torch.testing.assert_close(got, expected, rtol=0.05, atol=0.05)

    def test_what_allow_ops_leaves_out_stays_float(self):
        import torch

        ep, got, expected = self.quantized(['cpu', 'npu'], {'npu': {'exclude': ['head']}})
        targets = call_targets(ep)
        self.assertEqual(targets.count('aten._int_mm.default'), 1)        # the conv only
        self.assertIn('aten.linear.default', targets)
        torch.testing.assert_close(got, expected, rtol=0.05, atol=0.05)

    def test_the_embedding_is_quantized_whatever_allow_ops_says(self):
        import torch
        from src.export.frontend.quantization import quantize
        from src.export.pipeline import quantized_nodes

        net = torch.nn.Embedding(16, 8)
        ids = torch.tensor([[1, 2, 3]])
        keep = quantized_nodes(config(['cpu', 'npu'], {'npu': {'ops': []}}))
        ep = quantize({'forward': torch.export.export(net, (ids,), strict=False)}, 'w8a8', {}, keep)['forward']
        self.assertNotIn('aten.embedding.default', call_targets(ep))
        self.assertTrue(any(t.dtype == torch.int8 for t in ep.state_dict.values()))


if __name__ == '__main__':
    unittest.main()
