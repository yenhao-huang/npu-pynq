"""The export front end's stages import one way:

    every stage stands alone;  pipeline and cli above all

load builds a float model but never exports or quantizes it; quantization
takes ExportedPrograms from anywhere; export_graph never loads or lowers; to_mlir only
consumes ExportedPrograms. Only pipeline.py passes a model from one to the next."""

import ast
from pathlib import Path
import re
import unittest

FRONTEND = Path(__file__).resolve().parents[2] / 'export' / 'frontend'
EXPORT = FRONTEND.parent
# Each device's compile-time code (claim rule, layout, packing, program
# generation) lives in its delegate, src/export/backend/delegates/<device>/;
# src/vendors/ keeps only spec/ and driver/.
DEVICES = EXPORT / 'backend' / 'delegates'
# Each device's folder, its codegen library, and the vendor module that
# defines the Limits its spec/layout.h ports.
DEVICE_LIBRARIES = ((DEVICES / 'npu', 'NpuCodegen', 'src.vendors.npu_pynq.spec.isa'),
                    (DEVICES / 'risc_v_npu', 'RvNpuCodegen', 'src.vendors.risc_v_npu.spec.layout'))
ABOVE = ('src.export.pipeline', 'src.export.cli')
STAGES = ('load', 'quantization', 'export_graph', 'to_mlir')

# stage -> front-end stages its modules must not import
FORBIDDEN = {
    'quantization': ('load', 'export_graph', 'to_mlir'),
    'load': ('quantization', 'export_graph', 'to_mlir'),
    'export_graph': ('load', 'quantization', 'to_mlir'),
    'to_mlir': ('load', 'quantization', 'export_graph'),
}


def imports(path: Path) -> list[str]:
    """Every module ``path`` imports, nested imports included."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.append(node.module)
            names += [f'{node.module}.{alias.name}' for alias in node.names]
    return names


class ExportLayeringTest(unittest.TestCase):
    def test_stages_import_one_way(self):
        for stage, forbidden in FORBIDDEN.items():
            for path in sorted((FRONTEND / stage).rglob('*.py')):
                for module in imports(path):
                    with self.subTest(path=path.relative_to(FRONTEND).as_posix(), module=module):
                        self.assertFalse(module.startswith(ABOVE), f'{path.name} imports {module}')
                        for target in forbidden:
                            self.assertFalse(module.startswith(f'src.export.frontend.{target}'),
                                             f'{path.name} imports {module}')

    def test_quantization_stages_never_import_each_other(self):
        # docs/rules/lib/register_quant.md: the Calibrator, the quantizers and the
        # Rewriter exchange plain data through quantize.py and share only
        # fx/utils/share.py; nothing under fx/ imports the driver.
        fx = FRONTEND / 'quantization' / 'fx'
        package = 'src.export.frontend.quantization'
        stages = {'calibrator': [fx / 'calibrator.py'], 'rewriter': [fx / 'rewriter.py'],
                  'quantizer': sorted((fx / 'quantizer').glob('*.py'))}
        self.assertTrue(all(p.is_file() for paths in stages.values() for p in paths))
        for stage, paths in stages.items():
            for path in paths:
                for module in imports(path):
                    with self.subTest(path=path.relative_to(FRONTEND).as_posix(), module=module):
                        self.assertFalse(module.startswith(f'{package}.quantize'), f'{path.name} imports {module}')
                        for other in stages:
                            if other != stage:
                                self.assertFalse(module.startswith(f'{package}.fx.{other}'),
                                                 f'{path.name} imports {module}')

    def test_a_quantizer_module_holds_only_its_class(self):
        # register_quant.md: fx/quantizer/<scheme>.py defines one QuantizedLayer
        # subclass and no module-level function; every helper is a member.
        for path in sorted((FRONTEND / 'quantization' / 'fx' / 'quantizer').glob('*.py')):
            if path.name == 'base.py':
                continue
            tree = ast.parse(path.read_text(encoding='utf-8'))
            with self.subTest(path=path.name):
                for i, node in enumerate(tree.body):
                    docstring = i == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                    self.assertTrue(docstring or isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef)),
                                    f'{path.name}:{node.lineno} is a {type(node).__name__} at module level')
                self.assertEqual(sum(isinstance(n, ast.ClassDef) for n in tree.body), 1)

    def test_quantization_knows_no_device(self):
        # docs/rules/lib/register_quant.md
        for path in sorted((FRONTEND / 'quantization').rglob('*.py')):
            with self.subTest(path=path.relative_to(FRONTEND).as_posix()):
                # npu not preceded by a letter: npu, Npu, risc_v_npu, but not "inputs".
                self.assertNotRegex(path.read_text(encoding='utf-8'), r'(?i)(?<![a-z])npu|src\.vendors|vendor')

    def test_an_npu_package_needs_a_scheme_the_npu_accepts(self):
        from src.export.pipeline import check_scheme

        check_scheme({'devices': ['cpu', 'npu'], 'quantization': 'w8a8'})
        check_scheme({'devices': ['cpu']})
        for scheme in (None, 'Int8WeightOnlyConfig'):
            with self.assertRaises(ValueError):
                check_scheme({'devices': ['cpu', 'npu'], 'quantization': scheme})
        check_scheme({'devices': ['cpu', 'risc_v_npu'], 'quantization': 'w8a8'})
        with self.assertRaises(ValueError):
            check_scheme({'devices': ['cpu', 'risc_v_npu'], 'quantization': None})

    def test_rules_cover_every_stage(self):
        stages = {p.name for p in FRONTEND.iterdir() if (p / '__init__.py').is_file()}
        self.assertEqual(set(FORBIDDEN), stages)
        self.assertEqual(set(STAGES), stages)

    def test_no_export_config_lives_under_src(self):
        # Configs belong to their demos in examples/ (docs/rules/filetree.md).
        configs = sorted(p.relative_to(EXPORT.parent).as_posix()
                         for pattern in ('*.yml', '*.yaml') for p in EXPORT.rglob(pattern))
        self.assertEqual(configs, [], 'move these to examples/<example>/')

    def test_runtime_and_vendor_never_import_export(self):
        src = FRONTEND.parents[1]
        for root in (src / 'runtime', src / 'vendors'):
            for path in sorted(root.rglob('*.py')):
                for module in imports(path):
                    with self.subTest(path=path.relative_to(src).as_posix(), module=module):
                        self.assertFalse(module.startswith('src.export'), f'{path.name} imports {module}')

    def test_common_imports_no_other_src_package(self):
        # src/common/ is the vocabulary export, vendors and runtime share; it
        # can stay below all three only if it imports none of them.
        src = FRONTEND.parents[1]
        for path in sorted((src / 'common').rglob('*.py')):
            for module in imports(path):
                with self.subTest(path=path.relative_to(src).as_posix(), module=module):
                    self.assertFalse(module.startswith('src.') and not module.startswith('src.common'),
                                     f'{path.name} imports {module}')


def link_libraries(cmake: Path, target: str) -> list[str]:
    """The libraries every target_link_libraries(``target`` ...) in ``cmake`` names."""
    text = re.sub(r'#.*', '', cmake.read_text(encoding='utf-8'))
    found = []
    for body in re.findall(rf'target_link_libraries\(\s*{re.escape(target)}\s+([^)]*)\)', text):
        found += [w for w in body.split() if w not in ('PRIVATE', 'PUBLIC', 'INTERFACE')]
    return found


INCLUDE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.M)


def includes(path: Path) -> list[tuple[str, str]]:
    """Every (delimiter, name) ``#include`` in ``path``."""
    return INCLUDE.findall(path.read_text(encoding='utf-8'))


class ExportToolLinkTest(unittest.TestCase):
    """docs/rules/lib/export_stages.md: the middle end takes a device's claim rule
    (the header-only delegates/<device>/allow_op.h), never its lowering or
    encoder (NpuCodegen, RvNpuCodegen)."""

    def test_middle_end_links_no_device_library(self):
        libraries = link_libraries(EXPORT / 'middle-end' / 'CMakeLists.txt', 'pynqo-middle-end')
        for _, codegen, _ in DEVICE_LIBRARIES:
            with self.subTest(library=codegen):
                self.assertNotIn(codegen, libraries)
        self.assertNotIn('MLIR', libraries)
        cmake = re.sub(r'#.*', '', (EXPORT / 'middle-end' / 'CMakeLists.txt').read_text(encoding='utf-8'))
        self.assertNotIn('add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../backend', cmake)

    def test_middle_end_includes_only_the_claim_rule_from_a_delegate(self):
        middle = EXPORT / 'middle-end'
        allowed = {f'delegates/{folder.name}/allow_op.h' for folder, _, _ in DEVICE_LIBRARIES}
        seen = set()
        for path in sorted([*middle.rglob('*.cpp'), *middle.rglob('*.h')]):
            for _, name in includes(path):
                with self.subTest(path=path.relative_to(middle).as_posix(), include=name):
                    self.assertNotIn('backend/', name)
                    self.assertNotIn('../', name)
                    if name.startswith('delegates/'):
                        self.assertIn(name, allowed)
                        seen.add(name)
        self.assertEqual(seen, allowed)

    def test_claim_rule_includes_upstream_mlir_only(self):
        # Each tool compiles allow_op.h against its own MLIR (the middle end
        # links static components, the back end the monolithic library).
        for folder, _, _ in DEVICE_LIBRARIES:
            path = folder / 'allow_op.h'
            for delimiter, name in includes(path):
                with self.subTest(path=path.relative_to(DEVICES).as_posix(), include=name):
                    self.assertEqual(delimiter, '"')
                    self.assertTrue(name.startswith('mlir/'), name)

    def test_pynqo_dialect_is_backend_only_and_device_free(self):
        # backend/dialect/pynqo (issue #219): pynqo.gemm, shared by the
        # delegates, linked by pynqo-backend alone, never by the middle end
        # nor by a codegen library, and knowing no device.
        dialect = EXPORT / 'backend' / 'dialect' / 'pynqo'
        self.assertEqual(link_libraries(dialect / 'CMakeLists.txt', 'PynqoDialect'), ['MLIR'])
        self.assertIn('PynqoDialect', link_libraries(EXPORT / 'backend' / 'CMakeLists.txt', 'pynqo-backend'))
        for path in sorted([*dialect.glob('*.cpp'), *dialect.glob('*.h')]):
            for _, name in includes(path):
                with self.subTest(path=path.name, include=name):
                    self.assertTrue(name.startswith('mlir/') or name.startswith('Pynqo'), name)
        middle = EXPORT / 'middle-end'
        cmake = re.sub(r'#.*', '', (middle / 'CMakeLists.txt').read_text(encoding='utf-8'))
        self.assertNotIn('dialect/pynqo', cmake)
        self.assertNotIn('PynqoDialect', cmake)
        for path in sorted([*middle.rglob('*.cpp'), *middle.rglob('*.h')]):
            with self.subTest(path=path.relative_to(middle).as_posix()):
                self.assertNotIn('PynqoDialect', path.read_text(encoding='utf-8'))

    def test_codegen_library_is_never_shared(self):
        for folder, codegen, _ in DEVICE_LIBRARIES:
            with self.subTest(library=codegen):
                self.assertEqual(link_libraries(folder / 'CMakeLists.txt', codegen), ['MLIR'])

    def test_device_attributes_are_spelled_alike_in_both_tools(self):
        spelled = re.compile(r'"(pynqo\.\w+)"')
        middle = set(spelled.findall((EXPORT / 'middle-end' / 'linalg' / 'transforms' / 'Passes.h')
                                     .read_text(encoding='utf-8')))
        backend = set()
        for name in ('pynqo_backend.cpp', 'cpu/delegate_abi/delegate_calls.cpp',
                     'cpu/profiling/kernel_probes.cpp',
                     'delegates/npu/compile.cpp', 'delegates/risc_v_npu/compile.cpp'):
            backend |= set(spelled.findall((EXPORT / 'backend' / name).read_text(encoding='utf-8')))
        self.assertEqual(middle, {'pynqo.devices', 'pynqo.device', 'pynqo.delegate_id', 'pynqo.kernel_id'})
        self.assertEqual(backend, middle)


def cpp_limits(layout_h: Path) -> dict[str, int]:
    """The defaults of ``struct Limits`` in a delegate's spec/layout.h."""
    body = re.search(r'struct Limits \{([^}]*)\}', layout_h.read_text(encoding='utf-8')).group(1)
    return {name: int(value) for name, value in re.findall(r'(\w+)\s*=\s*(\d+)', body)}


class DelegateSpecTest(unittest.TestCase):
    """A delegate's spec/ is a hand port of its vendor's spec/*.py: the
    constants must agree."""

    def test_limits_match_the_vendor_spec(self):
        import importlib
        for folder, _, vendor in DEVICE_LIBRARIES:
            limits = importlib.import_module(vendor).Limits()
            with self.subTest(device=folder.name):
                self.assertEqual(cpp_limits(folder / 'spec' / 'layout.h'),
                                 {'rows': limits.rows, 'columns': limits.columns, 'maxK': limits.max_k})

    def test_npu_opcodes_match_the_vendor_isa(self):
        from src.vendors.npu_pynq.spec import isa
        text = (DEVICES / 'npu' / 'spec' / 'isa.cpp').read_text(encoding='utf-8')
        opcodes = dict(re.findall(r'\b(OP_\w+) = (0x[0-9A-Fa-f]+)', text))
        self.assertTrue(opcodes)
        for name, value in opcodes.items():
            with self.subTest(opcode=name):
                self.assertEqual(int(value, 16), getattr(isa, name))


if __name__ == '__main__':
    unittest.main()
