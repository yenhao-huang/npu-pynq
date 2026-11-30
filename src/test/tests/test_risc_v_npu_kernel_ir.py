"""pynqo-backend's risc_v_npu kernels: the shape of their tiled IR (issue #219).

Each GEMM shape gets its own kernel with the shape built in: the claimed
subgraph (``mlir/subgraph``), tiled in C++ by ``tileGemm`` (``mlir/tiling``,
upstream ``scf::tileUsingSCF``) in the order ``mi -> kc -> ni`` over the whole
of N (a task runs once; there are no segments), bufferized (``mlir/pipeline``),
each tiled ``linalg.matmul`` turned into one ``pynqo.gemm`` job
(``convert-linalg-to-pynqo``) and that into MMIO stores in the LLVM dialect
(``convert-pynqo-to-llvm``). With ``--keep-ir`` the back end writes each stage
of kernel ``i`` as ``risc_v_npu/kernel<i>.<n>-<stage>.mlir`` (``0-subgraph``,
``1-tiling``, ``2-bufferize``, ``3-pynqo``, ``4-llvm``). This test locks three
facts of that chain:

- In the stage right before ``pynqo`` there is exactly one
  ``linalg.matmul``, innermost in three nested ``scf.for`` loops, and those
  loops are, outermost first, the M tile, the K chunk and the N tile. The loops
  are told apart by what the matmul's operands depend on: A on the M and K
  loops, B on the K and N loops. Every slice (``memref.subview`` or
  ``tensor.extract_slice``) sits inside the loop nest (A's may be hoisted out
  of the N loop): no column range is cut out of B and C before the loops, so
  the N loop covers the whole of N.
- After ``pynqo`` no ``linalg.matmul`` is left and every ``pynqo.gemm`` (one
  NPU job per execution) sits inside the same three loops.
- No ``pynqo.`` op is left after ``llvm``.

The job sequence the kernels issue is checked by test_risc_v_npu_backend.py;
this test only guards the IR shape, so a change to the tiling shows up here
before it shows up as a different job list.

Skipped where pynqo-backend is not built (``PYNQO_BACKEND_BUILD`` points at a
build, as in test_risc_v_npu_backend.py).
"""

from pathlib import Path
import re
import tempfile
import unittest

from src.export import pipeline
from src.test.tests.test_risc_v_npu_backend import backend_tool, tool_is_built, write_model

STAGE_FILE = re.compile(r'^kernel(\d+)\.(\d+)-([A-Za-z0-9_]+)\.mlir$')
#: The stages every kernel goes through, in order (risc_v_npu/compile.cpp).
STAGES = ('subgraph', 'tiling', 'bufferize', 'pynqo', 'llvm')
SSA = re.compile(r'%[A-Za-z0-9_$.\-]+(?:#\d+)?')
FOR = re.compile(r'\bscf\.for\s+(%[A-Za-z0-9_$.\-]+)\s*=')
ITER_ARGS = re.compile(r'iter_args\(([^)]*)\)')


def keep_ir(d: Path, m: int = 33, k: int = 600, n: int = 40) -> dict[int, list[tuple[int, str, str]]]:
    """Run pynqo-backend with --keep-ir on one GEMM; per kernel, its stages in order."""
    model = write_model(d / 'in', 'risc_v_npu', m, k, n)
    out = d / 'out'
    pipeline._linux(f"{backend_tool()} '{pipeline._linux_path(model)}' --out '{pipeline._linux_path(out)}' "
                    f"--devices cpu,risc_v_npu --cpus arm-cortex-a9 --keep-ir")
    kernels: dict[int, list[tuple[int, str, str]]] = {}
    for path in (out / 'risc_v_npu').iterdir():
        match = STAGE_FILE.match(path.name)
        if match:
            kernels.setdefault(int(match[1]), []).append((int(match[2]), match[3],
                                                          path.read_text(encoding='utf-8')))
    return {kernel: sorted(stages) for kernel, stages in kernels.items()}


def _ssa_root(name: str) -> str:
    """``%0#1`` and ``%0`` are the same defining op."""
    return name.split('#', 1)[0]


def loop_nest_of_matmuls(text: str, op: str = 'linalg.matmul') -> list[tuple[list[str], list[str], list[str]]]:
    """Per ``op``: its enclosing ``scf.for`` ivs (outermost first) and its two ins operands.

    A small reader of printed MLIR (one op per line, regions opened by a
    trailing ``{`` and closed by a leading ``}``), enough for the kernel.
    """
    stack: list[str | None] = []      # per open region: the scf.for iv, or None
    result = []
    for raw in text.split('\n'):
        line = raw.strip()
        closes = len(line) - len(line.lstrip('}'))
        for _ in range(closes):
            if stack:
                stack.pop()
        if re.search(rf'\b{re.escape(op)}\b', line):
            ins = re.search(r'\bins\(([^:]*):', line)
            operands = SSA.findall(ins[1]) if ins else []
            result.append(([iv for iv in stack if iv], operands[:1], operands[1:2]))
        # A line like "} else {" or "}) {" closes then opens.
        opens = line.count('{') - line.count('}') + closes
        loop = FOR.search(line)
        for i in range(max(opens, 0)):
            stack.append(loop[1] if loop and i == 0 else None)
    return result


def slices_outside(text: str, depth: int) -> list[str]:
    """The subview / extract_slice lines nested in fewer than ``depth`` scf.for."""
    stack: list[bool] = []            # per open region: is it a scf.for body
    outside = []
    for raw in text.split('\n'):
        line = raw.strip()
        closes = len(line) - len(line.lstrip('}'))
        for _ in range(closes):
            if stack:
                stack.pop()
        if ('memref.subview' in line or 'tensor.extract_slice' in line) and sum(stack) < depth:
            outside.append(line)
        opens = line.count('{') - line.count('}') + closes
        loop = FOR.search(line) is not None
        for i in range(max(opens, 0)):
            stack.append(loop and i == 0)
    return outside


def dependencies(text: str) -> dict[str, set[str]]:
    """Per SSA value: the values its defining line uses (a scf.for iv is a leaf)."""
    deps: dict[str, set[str]] = {}
    for raw in text.split('\n'):
        line = raw.strip()
        lhs, sep, rhs = line.partition(' = ')
        if not sep or not lhs.startswith('%'):
            continue
        if FOR.search(line):
            # iter_args are leaves too: they carry C, never an A or B address.
            continue
        rhs = ITER_ARGS.sub('', rhs)
        used = {_ssa_root(v) for v in SSA.findall(rhs)}
        for name in SSA.findall(lhs):
            deps[_ssa_root(name)] = used
        # "%a:2 = ..." defines %a#0 and %a#1, both rooted at %a.
    return deps


def reaches(deps: dict[str, set[str]], value: str, ivs: set[str]) -> set[str]:
    """The loop ivs ``value`` depends on, transitively."""
    seen, todo, found = set(), [_ssa_root(value)], set()
    while todo:
        v = todo.pop()
        if v in seen:
            continue
        seen.add(v)
        if v in ivs:
            found.add(v)
        todo.extend(deps.get(v, ()))
    return found


@unittest.skipUnless(tool_is_built(), 'pynqo-backend is not built')
class RiscvNpuKernelIrTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as d:
            cls.kernels = keep_ir(Path(d))
        # One GEMM, one shape: one kernel.
        cls.stages = cls.kernels.get(0, [])

    def stage(self, name: str) -> tuple[int, str]:
        for index, (n, stage, text) in enumerate(self.stages):
            if stage == name:
                return index, text
        self.fail(f'no kernel0.<n>-{name}.mlir among {[(n, s) for n, s, _ in self.stages]}')

    def test_one_kernel_and_its_stages_in_order(self):
        self.assertEqual(sorted(self.kernels), [0], 'one GEMM shape, one kernel')
        self.assertEqual([n for n, _, _ in self.stages], list(range(len(self.stages))))
        self.assertEqual(tuple(stage for _, stage, _ in self.stages), STAGES)

    def test_before_pynqo_one_matmul_in_m_k_n_loops(self):
        index, _ = self.stage('pynqo')
        n, name, text = self.stages[index - 1]
        nests = loop_nest_of_matmuls(text)
        self.assertEqual(len(nests), 1, f'kernel0.{n}-{name}.mlir: one linalg.matmul expected')
        ivs, a, b = nests[0]
        self.assertEqual(len(ivs), 3, f'kernel0.{n}-{name}.mlir: the matmul is in {len(ivs)} scf.for, not 3')
        self.assertTrue(a and b, 'the matmul has two ins operands')
        deps = dependencies(text)
        loops = set(ivs)
        on_a, on_b = reaches(deps, a[0], loops), reaches(deps, b[0], loops)
        mi, kc, ni = ivs
        # A[mi, kc], B[kc, ni]: the outer loop moves only A, the middle one
        # both, the inner one only B.
        self.assertEqual((on_a, on_b), ({mi, kc}, {kc, ni}),
                         f'loops {ivs}: A depends on {sorted(on_a)}, B on {sorted(on_b)}; '
                         'expected the order m, k, n')
        self.assertEqual(slices_outside(text, 1), [],
                         f'kernel0.{n}-{name}.mlir: slices before the loops (a column range?)')

    def test_after_pynqo_one_gemm_per_job_and_no_matmul(self):
        _, text = self.stage('pynqo')
        self.assertNotIn('linalg.matmul', text)
        gemms = loop_nest_of_matmuls(text, 'pynqo.gemm')
        self.assertTrue(gemms, 'no pynqo.gemm after convert-linalg-to-pynqo')
        for ivs, _, _ in gemms:
            self.assertEqual(len(ivs), 3, f'a pynqo.gemm in {len(ivs)} scf.for, not the m, k, n loops')

    def test_no_pynqo_op_after_llvm(self):
        _, text = self.stage('llvm')
        # An op starts a line (after its results); pynqo.* attributes do not.
        self.assertNotRegex(text, r'(?m)^\s*(%[\w#:, %]+=\s*)?"?pynqo\.\w+',
                            'a pynqo op survived convert-pynqo-to-llvm')
        self.assertNotIn('linalg.', text)


if __name__ == '__main__':
    unittest.main()
