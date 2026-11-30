"""src/test/model/rv_kernel_sim.py: the risc_v_npu kernel's job-sequence checker.

Without a package the tests build their own: a small RV32IM kernel written
here with ``rv32asm`` that issues the jobs the way the risc_v_npu kernel does
(M tiles, K chunks, the run's column tiles; parameters read from DATA_BASE),
in two flavours: format 2 (one run per segment, the parameter block with
NI_LO/NI_HI) and format 3 (issue #219: one run per task over every column
tile, the parameter block of spec/layout.py), and an ``rv_programs.txt`` table
for a few shapes laid out by ``spec/layout.py``. The checker must accept each
kernel against the layout model and against itself, accept format 2 against
format 3 (ADDR_B of multi-segment tasks checked against the whole-task layout),
accept a variant that only adds non-doorbell register traffic, and reject
variants that issue a different job sequence or drop a FENCE fault.

``RV_KERNEL_SIM_PACKAGE`` points at an exported package (rv_programs.txt
format 2 or 3) to check against the layout model; with
``RV_KERNEL_SIM_BASELINE`` as well, the package is compared job for job with
that baseline (issue #219: the rebuilt kernel against dev's).
"""

import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest

from src.test.model import rv_kernel_sim as sim
from src.test.vectors.risc_v_npu.rv32asm import Assembler, i_type
from src.vendors.risc_v_npu.spec.layout import BLOCK_ALIGN, GemmPlan, align, plan_gemm

PARAM_BYTES = sim.FORMAT2_PARAM_BYTES

MMIO = sim.MMIO_BASE
R = sim.R
CSR_MTVEC = 0x305


def offsets(version: int) -> dict[str, int]:
    """Byte offsets of the parameter words in the format's block."""
    names = sim.FORMAT2_PARAM_NAMES if version == 2 else sim.FORMAT3_PARAM_NAMES
    return {name: 4 * i for i, name in enumerate(names)}


def constants(p: GemmPlan, c_base: int, b_base: int) -> dict[str, int]:
    """What a format-4 kernel bakes in for its shape (A at 0)."""
    return {'M': p.m, 'N': p.n, 'K': p.k, 'TM': p.tm, 'TN': p.tn, 'TK': p.tk, 'MT': p.mt, 'KT': p.kt,
            'NT': p.nt, 'A_BASE': 0, 'C_BASE': c_base, 'B_BASE': b_base, 'B_PANEL': p.b_panel,
            'C_PLANE': p.c_plane_bytes()}


def reference_kernel(version: int = 3, rebase_b: bool = True, b_bias: int = 0, honour_fence: bool = True,
                     chatty: bool = False, ecall: bool = False, consts: dict[str, int] | None = None) -> bytes:
    """An RV32IM kernel issuing the risc_v_npu job order for one table format.

    Format 2 runs the column tiles [NI_LO, NI_HI) of a segment whose B block
    is staged at B_BASE; format 3 runs [0, NT) over the whole task's B;
    format 4 does the same as 3 with its shape's ``consts`` built in (``li``)
    instead of read from a parameter block.
    ``rebase_b=False`` (format 2) forgets to subtract NI_LO * B_PANEL from the
    B base (a wrong ADDR_B from the second segment on); ``b_bias`` moves every
    ADDR_B; ``honour_fence=False`` returns 0 whatever FENCE says; ``chatty``
    rewrites SHAPE_K and ADDR_A and reads STATUS before every doorbell
    (allowed: the jobs stay the same); ``ecall`` traps before the first job.
    """
    P = offsets(3 if version == 4 else version)
    a = Assembler()

    def param(reg: str, name: str) -> None:
        if version == 4:
            a.li(reg, consts[name])
        else:
            a.lw(reg, P[name], 's0')
    a.la('t0', 'trap')
    a.word(i_type(CSR_MTVEC, 5, 1, 0, 0x73))          # csrw mtvec, t0
    a.li('s11', MMIO)
    a.lw('s0', R.DATA_BASE, 's11')
    for reg, name in (('s1', 'M'), ('s2', 'N'), ('s3', 'K'), ('s4', 'TM'), ('s5', 'TN'),
                      ('s6', 'TK'), ('s7', 'MT'), ('s8', 'KT'), ('a6', 'B_PANEL'), ('a7', 'C_PLANE')):
        param(reg, name)
    if version == 2:
        a.lw('s9', P['NI_LO'], 's0')
        a.lw('s10', P['NI_HI'], 's0')
    else:
        a.li('s9', 0)
        param('s10', 'NT')
    if ecall:
        a.ecall()
    param('a0', 'A_BASE')
    a.add('a0', 'a0', 's0')                           # A
    param('a1', 'C_BASE')
    a.add('a1', 'a1', 's0')                           # C
    param('a2', 'B_BASE')
    a.add('a2', 'a2', 's0')
    if rebase_b and version == 2:
        a.mul('t0', 's9', 'a6')
        a.sub('a2', 'a2', 't0')                       # B - NI_LO * B_PANEL
    if b_bias:
        a.addi('a2', 'a2', b_bias)
    a.mul('a3', 's4', 's6')                           # kt * align8(tm * tk)
    a.addi('a3', 'a3', 7)
    a.andi('a3', 'a3', -8)
    a.mul('a3', 'a3', 's8')
    param('t0', 'NT')                                 # nt * align8(4 * tm * tn)
    a.mul('a4', 's4', 's5')
    a.slli('a4', 'a4', 2)
    a.addi('a4', 'a4', 7)
    a.andi('a4', 'a4', -8)
    a.mul('a4', 'a4', 't0')
    a.mul('a5', 's6', 's5')                           # align8(tk * tn)
    a.addi('a5', 'a5', 7)
    a.andi('a5', 'a5', -8)

    a.li('t0', 0)                                     # mi
    a.label('mi')
    a.bge('t0', 's7', 'mi_end')
    a.mul('t3', 't0', 's4')                           # mI = min(tm, m - mi * tm)
    a.sub('t3', 's1', 't3')
    a.ble('t3', 's4', 'mi_ok')
    a.mv('t3', 's4')
    a.label('mi_ok')
    a.mul('t4', 't0', 'a3')
    a.add('t4', 't4', 'a0')                           # aRow
    a.mul('t5', 't3', 's6')
    a.addi('t5', 't5', 7)
    a.andi('t5', 't5', -8)                            # aStep
    a.mul('t6', 't0', 'a4')
    a.add('t6', 't6', 'a1')                           # cRow
    a.mul('gp', 't3', 's5')
    a.slli('gp', 'gp', 2)
    a.addi('gp', 'gp', 7)
    a.andi('gp', 'gp', -8)                            # cStride
    a.li('t1', 0)                                     # kc
    a.label('kc')
    a.bge('t1', 's8', 'kc_end')
    a.mul('sp', 't1', 's6')                           # kC = min(tk, k - kc * tk)
    a.sub('sp', 's3', 'sp')
    a.ble('sp', 's6', 'kc_ok')
    a.mv('sp', 's6')
    a.label('kc_ok')
    a.sw('sp', R.SHAPE_K, 's11')
    a.mul('sp', 't1', 't5')
    a.add('sp', 'sp', 't4')
    a.sw('sp', R.ADDR_A, 's11')
    a.mul('tp', 't1', 'a5')
    a.add('tp', 'tp', 'a2')                           # bK
    a.mul('ra', 't1', 'a7')
    a.add('ra', 'ra', 't6')                           # cK
    a.mv('t2', 's9')                                  # ni
    a.label('ni')
    a.bge('t2', 's10', 'ni_end')
    if chatty:
        a.sw('zero', R.SHAPE_K, 's11')
        a.sw('zero', R.ADDR_A, 's11')
        a.lw('zero', R.STATUS, 's11')
        a.mul('sp', 't1', 's6')
        a.sub('sp', 's3', 'sp')
        a.ble('sp', 's6', 'chatty_ok')
        a.mv('sp', 's6')
        a.label('chatty_ok')
        a.sw('sp', R.SHAPE_K, 's11')
        a.mul('sp', 't1', 't5')
        a.add('sp', 'sp', 't4')
        a.sw('sp', R.ADDR_A, 's11')
    a.mul('sp', 't2', 's5')                           # nI = min(tn, n - ni * tn)
    a.sub('sp', 's2', 'sp')
    a.ble('sp', 's5', 'ni_ok')
    a.mv('sp', 's5')
    a.label('ni_ok')
    a.slli('sp', 'sp', 16)
    a.or_('sp', 'sp', 't3')
    a.sw('sp', R.SHAPE_MN, 's11')
    a.mul('sp', 't2', 'a6')
    a.add('sp', 'sp', 'tp')
    a.sw('sp', R.ADDR_B, 's11')
    a.mul('sp', 't2', 'gp')
    a.add('sp', 'sp', 'ra')
    a.sw('sp', R.ADDR_C, 's11')
    a.li('sp', 1)
    a.sw('sp', R.DOORBELL, 's11')
    a.addi('t2', 't2', 1)
    a.j('ni')
    a.label('ni_end')
    a.addi('t1', 't1', 1)
    a.j('kc')
    a.label('kc_end')
    a.addi('t0', 't0', 1)
    a.j('mi')
    a.label('mi_end')

    a.lw('t0', R.FENCE, 's11')
    a.li('a0', 0)
    if honour_fence:
        a.andi('t1', 't0', 2)
        a.beqz('t1', 'ok')
        a.srli('a0', 't0', 8)
        a.andi('a0', 'a0', 0xFF)
        a.label('ok')
    a.sw('a0', R.DONE, 's11')
    a.label('spin')
    a.j('spin')
    a.label('trap')
    a.li('t0', MMIO)
    a.li('t1', 0x20)
    a.sw('t1', R.DONE, 't0')
    a.label('spin2')
    a.j('spin2')
    return a.assemble()


#: (m, k, n, segment bytes): partial tiles, several K chunks, several segments.
SHAPES = [(33, 320, 20, 4 << 20), (17, 300, 40, 1), (40, 600, 50, 1), (20, 100, 70, 3200),
          (1, 513, 33, 1), (4, 8, 8, 4 << 20), (4, 8, 8, 4 << 20)]


def write_package(d: Path, image: bytes | None, version: int = 3, shapes=SHAPES,
                  kernel=None, split_kernels: bool = False) -> Path:
    """A risc_v_npu package's rv_programs.txt (format 2, 3 or 4) and rv_programs.bin.

    Format 4 builds one kernel per GEMM shape, numbered in first-use order:
    ``kernel(plan, c_base, b_base)`` gives its image (default: the reference
    kernel with the shape's constants); ``split_kernels`` gives every task its
    own kernel (no dedupe)."""
    d.mkdir(parents=True, exist_ok=True)
    pad = lambda blob: blob + bytes(-len(blob) % 8)   # noqa: E731
    a_base = 0 if version == 4 else sim.FORMAT2_PARAM_BYTES
    tasks, kernels, index_of = [], [], {}
    offset = 0
    for tid, (m, k, n, limit) in enumerate(shapes):
        plan = plan_gemm(m, n, k)
        c_base = align(a_base + plan.a_bytes, BLOCK_ALIGN)
        b_base = align(c_base + plan.c_bytes, BLOCK_ALIGN)
        head = f'{m} {n} {k} {plan.tm} {plan.tn} {plan.tk} {plan.a_bytes} {c_base} {plan.c_bytes} {b_base}'
        if version == 2:
            per = max(1, limit // plan.b_panel)
            segs = [(lo, min(lo + per, plan.nt)) for lo in range(0, plan.nt, per)]
            tasks.append(f'task {tid} {head} {len(segs)}')
            tasks += [f'seg {lo} {hi} {offset + lo * plan.b_panel} {(hi - lo) * plan.b_panel}' for lo, hi in segs]
        elif version == 3:
            tasks.append(f'task {tid} {head} {offset} {plan.nt * plan.b_panel}')
        else:
            key = tid if split_kernels else (m, n, k)
            if key not in index_of:
                index_of[key] = len(kernels)
                kernels.append(pad(kernel(plan, c_base, b_base) if kernel else
                                   reference_kernel(4, consts=constants(plan, c_base, b_base))))
            tasks.append(f'task {tid} {index_of[key]} {head} {offset} {plan.nt * plan.b_panel}')
        offset += plan.nt * plan.b_panel
    if version == 4:
        lines = [f'rv-programs 4 16 16 256 {len(kernels)} {len(shapes)}']
        at = 0
        for i, blob in enumerate(kernels):
            lines.append(f'kernel {i} {at} {len(blob)} {len(blob) + 1024}')
            at += len(blob)
        blob = b''.join(kernels)
    else:
        blob = pad(image)
        lines = [f'rv-programs {version} 16 16 256 {len(blob)} {len(blob) + 1024} {len(shapes)}']
    (d / 'rv_programs.txt').write_text('\n'.join(lines + tasks) + '\n')
    (d / 'rv_programs.bin').write_bytes(blob)
    return d


def main_quiet(*args: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = sim.main(list(args))
    return code, out.getvalue()


class CompressedTests(unittest.TestCase):
    #: Each RV32C encoding and its RV32I/M form, both checked with
    #: llvm-mc -triple=riscv32 -mattr=+c,+m (-disassemble -riscv-no-aliases).
    PAIRS = [(0x0808, 0x01010513), (0x450c, 0x00852583), (0xdfec, 0x06b7ae23), (0x1575, 0xffd50513),
             (0x0001, 0x00000013), (0x2ffd, 0x7fe000ef), (0x5781, 0xfe000793), (0x7139, 0xfc010113),
             (0x7305, 0xfffe1337), (0x817d, 0x01f55513), (0x8585, 0x4015d593), (0x9a7d, 0xfff67613),
             (0x8e99, 0x40e686b3), (0x8eb9, 0x00e6c6b3), (0x8ed9, 0x00e6e6b3), (0x8ef9, 0x00e6f6b3),
             (0xb001, 0x801ff06f), (0xd101, 0xf00500e3), (0xecfd, 0x0e049f63), (0x02fe, 0x01f29293),
             (0x50fe, 0x0fc12083), (0x8082, 0x00008067), (0x857e, 0x01f00533), (0x9002, 0x00100073),
             (0x9282, 0x000280e7), (0x9426, 0x00940433), (0xc07e, 0x01f12023)]

    def test_expansion_matches_llvm_mc(self):
        for c, u in self.PAIRS:
            self.assertEqual(sim.expand16(c), u, f'{c:#06x}')

    def test_illegal_encodings_are_refused(self):
        # all zeros; c.fld, c.flw (no F/D); c.srli with shamt[5] (RV64); c.subw (RV64); c.lwsp to x0
        for c in (0x0000, 0x2000, 0x6000, 0x9005, 0x9c01, 0x4002):
            with self.assertRaises(sim.SimError, msg=f'{c:#06x}'):
                sim.expand16(c)


class KernelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def package(self, name: str, version: int = 3, **variant) -> Path:
        if version == 4:
            return write_package(self.dir / name, None, 4)
        return write_package(self.dir / name, reference_kernel(version, **variant), version)

    def test_reference_kernels_match_the_layout_model(self):
        for version in (2, 3, 4):
            pkg = sim.read_package(self.package(f'ref{version}', version))
            self.assertEqual(pkg.format, version)
            report = sim.compare(pkg)
            self.assertTrue(report.ok, '\n'.join(report.failures))
            self.assertEqual(report.tasks, len(SHAPES))
            self.assertEqual(report.runs['kernel'], sum(len(t.segments) for t in pkg.tasks))
            self.assertEqual(report.jobs, sum(t.plan.jobs for t in pkg.tasks))

    def test_format_2_has_segments_and_format_3_none(self):
        two = sim.read_package(self.package('ref2', 2))
        three = sim.read_package(self.package('ref3', 3))
        self.assertGreater(sum(len(t.segments) for t in two.tasks), len(SHAPES))
        self.assertEqual([len(t.segments) for t in three.tasks], [1] * len(SHAPES))
        self.assertEqual([(t.weight_offset, t.b_bytes) for t in two.tasks],
                         [(t.weight_offset, t.b_bytes) for t in three.tasks])

    def test_parameter_blocks_are_what_the_driver_writes(self):
        pkg = sim.read_package(self.package('ref2', 2))
        task = pkg.tasks[2]
        words = sim.param_block(task, task.segments[1], 2)
        P = offsets(2)
        value = lambda name: int.from_bytes(words[P[name]:P[name] + 4], 'little')  # noqa: E731
        self.assertEqual(len(words), sim.FORMAT2_PARAM_BYTES)
        self.assertEqual([value(n) for n in ('M', 'N', 'K', 'NI_LO', 'NI_HI', 'A_BASE')],
                         [40, 50, 600, task.segments[1].ni_lo, task.segments[1].ni_hi, 64])
        self.assertEqual(value('C_PLANE'), task.plan.c_plane_bytes())
        pkg = sim.read_package(self.package('ref3', 3))
        task = pkg.tasks[2]
        words = sim.param_block(task, task.segments[0], 3)
        P = offsets(3)
        self.assertEqual(len(words), PARAM_BYTES)
        self.assertEqual([value(n) for n in ('M', 'N', 'K', 'NT', 'A_BASE', 'B_BASE')],
                         [40, 50, 600, 4, PARAM_BYTES, task.b_base])

    def test_jobs_do_not_depend_on_the_load_address(self):
        pkg = sim.read_package(self.package('ref'))
        task = pkg.tasks[2]
        here = sim.run_segment(pkg, task, task.segments[0])
        there = sim.run_segment(pkg, task, task.segments[0], code_base=0x0234_5678 & ~7)
        self.assertEqual(here.jobs, there.jobs)

    def test_a_package_against_itself_passes(self):
        for version in (2, 3, 4):
            path = str(self.package(f'ref{version}', version))
            code, out = main_quiet(path, path, '--model')
            self.assertEqual(code, 0, out)
            self.assertIn(f'bases): {len(SHAPES)} tasks', out)

    def test_format_2_against_format_3(self):
        two = sim.read_package(self.package('ref2', 2))
        three = sim.read_package(self.package('ref3', 3))
        report = sim.compare(two, three, model=True)
        self.assertTrue(report.ok, '\n'.join(report.failures))
        multi = [t for t in two.tasks if len(t.segments) > 1]
        self.assertEqual(report.rebased_tasks, len(multi))
        self.assertEqual(report.rebased_jobs, sum(t.plan.jobs for t in multi))
        self.assertEqual(report.exact_tasks, len(SHAPES) - len(multi))
        self.assertEqual(report.exact_jobs + report.rebased_jobs, report.jobs)
        self.assertEqual((report.runs['old'], report.runs['new']),
                         (sum(len(t.segments) for t in two.tasks), len(SHAPES)))
        # The exception is real: a later segment's first ADDR_B is not the
        # whole-task block's (its B was staged at B_BASE on its own).
        task = multi[0]
        seg = task.segments[1]
        old = sim.run_segment(two, task, seg).jobs[0]
        new = sim.run_segment(three, three.tasks[task.id], three.tasks[task.id].segments[0]).jobs
        self.assertEqual(old[3] - sim.DATA_BASE, task.b_base)
        self.assertEqual(new[seg.ni_lo][3] - sim.DATA_BASE, task.b_base + seg.ni_lo * task.plan.b_panel)

    def test_a_wrong_whole_task_addr_b_fails(self):
        code, out = main_quiet(str(self.package('ref2', 2)), str(self.package('bias', 3, b_bias=8)))
        self.assertEqual(code, 1, out)
        self.assertIn('task 1 (m=17 n=40 k=300, 3 -> 1 runs): first job mismatch at job 0', out)
        self.assertIn('whole-task layout model vs new', out)

    def test_extra_register_writes_are_allowed(self):
        code, out = main_quiet(str(self.package('ref')), str(self.package('chatty', chatty=True)))
        self.assertEqual(code, 0, out)

    def test_a_different_job_sequence_fails(self):
        code, out = main_quiet(str(self.package('ref2', 2)), str(self.package('bad', 2, rebase_b=False)))
        self.assertEqual(code, 1, out)
        # Task 0 has one segment; the first wrong ADDR_B is task 1's second
        # segment, after the first segment's jobs (mt * kt = 2 * 2).
        self.assertIn('task 1 (m=17 n=40 k=300, 3 -> 3 runs): first job mismatch at job 4', out)
        self.assertIn('FAIL', out)

    def test_a_dropped_fence_fault_fails(self):
        self.assertEqual(sim.fault_path(sim.read_package(self.package('ref'))), [])
        problems = sim.fault_path(sim.read_package(self.package('deaf', honour_fence=False)), 'new')
        self.assertEqual(len(problems), 1, problems)
        self.assertIn('new kernel returned 0', problems[0])

    def test_a_trap_reaches_the_handler(self):
        pkg = sim.read_package(self.package('trap', ecall=True))
        task = pkg.tasks[0]
        run = sim.run_segment(pkg, task, task.segments[0])
        self.assertEqual(run.code, 0x20)
        self.assertEqual([cause for cause, _, _ in run.traps], [sim.CAUSE_ECALL_M])
        self.assertEqual(run.jobs, [])
        self.assertFalse(sim.compare(pkg).ok)

    def test_tables_must_agree(self):
        old = self.package('ref')
        new = write_package(self.dir / 'other', reference_kernel(), 3, SHAPES[:-2])
        code, out = main_quiet(str(old), str(new))
        self.assertEqual(code, 1)
        self.assertIn('records differ', out)


class Format4Tests(unittest.TestCase):
    """One kernel per GEMM shape, each in its own slot, no parameter block."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_kernels_are_deduplicated_by_shape(self):
        pkg = sim.read_package(write_package(self.dir / 'v4', None, 4))
        self.assertEqual(len(pkg.kernels), len(set(SHAPES[i][:3] for i in range(len(SHAPES)))))
        self.assertEqual(pkg.tasks[-1].kernel, pkg.tasks[-2].kernel)      # the repeated shape
        self.assertEqual(sim.check_kernels(pkg), [])
        self.assertEqual([k.slot for k in pkg.kernels],
                         [sum(align(k.mem_bytes, 64) for k in pkg.kernels[:i]) for i in range(len(pkg.kernels))])

    def test_against_format_3_addresses_compare_relative_to_each_layout(self):
        three = sim.read_package(write_package(self.dir / 'v3', reference_kernel(3), 3))
        four = sim.read_package(write_package(self.dir / 'v4', None, 4))
        report = sim.compare(three, four, model=True)
        self.assertTrue(report.ok, '\n'.join(report.failures))
        self.assertEqual((report.exact_tasks, report.exact_jobs), (len(SHAPES), report.jobs))
        # Raw, the addresses differ: A moved from 64 to 0.
        task = three.tasks[2]
        raw3 = sim.run_segment(three, task, task.segments[0]).jobs
        raw4 = sim.run_segment(four, four.tasks[2], four.tasks[2].segments[0]).jobs
        self.assertNotEqual(raw3, raw4)
        self.assertEqual(raw3[0][2] - raw4[0][2], 64)

    def test_against_format_2(self):
        two = sim.read_package(write_package(self.dir / 'v2', reference_kernel(2), 2))
        four = sim.read_package(write_package(self.dir / 'v4', None, 4))
        report = sim.compare(two, four, model=True)
        self.assertTrue(report.ok, '\n'.join(report.failures))
        multi = [t for t in two.tasks if len(t.segments) > 1]
        self.assertEqual((report.rebased_tasks, report.rebased_jobs), (len(multi), sum(t.plan.jobs for t in multi)))
        self.assertEqual(report.exact_jobs + report.rebased_jobs, report.jobs)
        self.assertEqual(report.runs['new'], len(SHAPES))

    def test_a_kernel_reading_the_data_block_fails(self):
        # The parameterized format-3 kernel, packaged as format 4: it reads a
        # parameter block the driver no longer writes.
        path = write_package(self.dir / 'reads', None, 4, kernel=lambda p, c, b: reference_kernel(3))
        code, out = main_quiet(str(path))
        self.assertEqual(code, 1, out)
        self.assertIn('outside the code slot, the parameter block and the MMIO window', out)

    def test_a_kernel_for_another_shape_fails(self):
        first = SHAPES[0]
        path = write_package(self.dir / 'wrong', None, 4,
                             kernel=lambda p, c, b: reference_kernel(4, consts=constants(
                                 plan_gemm(first[0], first[2], first[1]), c, b)))
        code, out = main_quiet(str(path))
        self.assertEqual(code, 1, out)
        self.assertIn('layout model vs kernel', out)

    def test_dedupe_problems_are_reported(self):
        split = sim.read_package(write_package(self.dir / 'split', None, 4, split_kernels=True))
        self.assertTrue(any('not deduplicated' in p for p in sim.check_kernels(split)), sim.check_kernels(split))
        # Two shapes on one kernel: point the last task at kernel 0.
        path = write_package(self.dir / 'shared', None, 4)
        lines = (path / 'rv_programs.txt').read_text().splitlines()
        f = lines[-1].split()
        f[2] = '0'
        lines[-1] = ' '.join(f)
        (path / 'rv_programs.txt').write_text('\n'.join(lines) + '\n')
        problems = sim.check_kernels(sim.read_package(path))
        self.assertTrue(any('serves both' in p for p in problems), problems)


@unittest.skipUnless(os.environ.get('RV_KERNEL_SIM_PACKAGE'), 'RV_KERNEL_SIM_PACKAGE is not set')
class ExportedPackageTests(unittest.TestCase):
    def test_package(self):
        args = [os.environ['RV_KERNEL_SIM_PACKAGE']]
        if os.environ.get('RV_KERNEL_SIM_BASELINE'):
            args.insert(0, os.environ['RV_KERNEL_SIM_BASELINE'])
        code, out = main_quiet(*args, '--model')
        self.assertEqual(code, 0, out)


if __name__ == '__main__':
    unittest.main()
