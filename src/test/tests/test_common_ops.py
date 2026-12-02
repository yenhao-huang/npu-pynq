"""src/common/ops.py: one name per op kind, one way to read a node's arguments.

    KINDS / kind_of     every table keyed by op kind uses these names: the
                        quantization OPS (fx/utils/share.py) and each
                        scheme's ops (schemes.py)
    args_of             schema names, positional or keyword, defaults filled
"""
import importlib.util
import unittest

HAVE_TORCH = importlib.util.find_spec('torch') is not None


def node_of(fn, *example):
    """The single call_function node of ``fn`` (one ATen op) captured on ``example``."""
    import torch

    class Net(torch.nn.Module):
        def forward(self, *xs):
            return fn(*xs)

    gm = torch.export.export(Net(), example, strict=False).module()
    nodes = [n for n in gm.graph.nodes
             if n.op == 'call_function' and str(n.target) != 'aten._assert_tensor_metadata.default']
    assert len(nodes) == 1, nodes
    return nodes[0]


@unittest.skipUnless(HAVE_TORCH, 'torch is required')
class KindsTest(unittest.TestCase):
    def test_every_kind_table_uses_the_common_names(self):
        from src.common.ops import KINDS
        from src.export.frontend.quantization.fx.utils.share import OPS
        from src.export.frontend.quantization.schemes import SCHEMES

        self.assertLessEqual(set(OPS), set(KINDS))
        for name, scheme in SCHEMES.items():
            with self.subTest(scheme=name):
                self.assertLessEqual(set(scheme.get('ops', ())), set(OPS))

    def test_kind_of(self):
        import torch

        from src.common.ops import kind_of

        node = node_of(torch.nn.functional.linear, torch.randn(2, 3), torch.randn(4, 3))
        self.assertEqual(kind_of(node), 'linear')
        self.assertIsNone(kind_of(node_of(torch.relu, torch.randn(2))))
        self.assertIsNone(kind_of('not a node'))


@unittest.skipUnless(HAVE_TORCH, 'torch is required')
class ArgsOfTest(unittest.TestCase):
    def test_keyword_positional_and_default_read_the_same(self):
        import torch

        from src.common.ops import args_of

        x, w = torch.randn(1, 3, 6, 6), torch.randn(4, 3, 3, 3)
        conv = torch.ops.aten.conv2d.default
        positional = args_of(node_of(lambda a, b: conv(a, b, None, [1, 1], [1, 1], [2, 2], 1), x, w))
        keyword = args_of(node_of(lambda a, b: conv(a, b, padding=[1, 1], dilation=[2, 2]), x, w))
        for args in (positional, keyword):
            with self.subTest(args=sorted(args)):
                self.assertEqual(args['dilation'], (2, 2))
                self.assertEqual(args['padding'], (1, 1))
                self.assertEqual(args['stride'], (1, 1))
                self.assertEqual(args['groups'], 1)
                self.assertIsNone(args['bias'])

    def test_attention_reads_schema_names(self):
        import torch

        from src.common.ops import args_of

        q = torch.randn(1, 2, 4, 8)
        args = args_of(node_of(lambda a, b, c: torch.nn.functional.scaled_dot_product_attention(
            a, b, c, is_causal=True), q, q, q))
        self.assertEqual(args['query'].op, 'placeholder')
        self.assertIsNone(args['attn_mask'])
        self.assertEqual(args['dropout_p'], 0.0)
        self.assertTrue(args['is_causal'])
        self.assertIsNone(args['scale'])


if __name__ == '__main__':
    unittest.main()
