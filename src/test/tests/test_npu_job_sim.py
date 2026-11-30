"""src/test/model/npu_job_sim.py: the npu delegate's job-sequence checker.

Without a package the tests write their own, encoding the programs here with
``spec/isa.py`` the way the npu delegate does (per M tile and K chunk: ADDR_A,
ADDR_B, ADDR_C, INCR, then a REPEATed GEMM over the full column tiles and the
narrow last tile peeled), in format 1 (one program per segment) and format 2
(issue #219: one program per task over the whole B). The checker must agree
with ``isa_sim.run``, accept each format against the layout model and against
itself, accept format 1 against format 2 (same set of jobs, new order the
layout model's), and reject an unrelocated ADDR_B and a program whose order
is not the layout model's.

``NPU_JOB_SIM_PACKAGE`` points at an exported package to check against the
layout model; with ``NPU_JOB_SIM_BASELINE`` as well, it is compared with that
baseline (issue #219: the rebuilt delegate against dev's).
"""

import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.test.model import isa_sim
from src.test.model import npu_job_sim as sim
from src.vendors.npu_pynq.spec import isa
from src.vendors.npu_pynq.spec.layout import GemmPlan, plan_gemm

#: (m, k, n, segment bytes): partial tiles, several K chunks, several segments.
SHAPES = [(33, 320, 20, 4 << 20), (17, 300, 40, 1), (40, 600, 50, 1), (20, 100, 70, 3200),
          (1, 513, 33, 1), (4, 8, 8, 4 << 20)]


def encode(p: GemmPlan, c_base: int, lo: int, hi: int, segment_order: bool = False) -> tuple[list[int], list[int]]:
    """One program over column tiles [lo, hi), B offsets from tile lo; returns
    the words and the ADDR_B word indices. ``segment_order`` issues it as a
    concatenation of one-tile runs (a whole-task program in the wrong order)."""
    words, rel = [], []
    groups = [(ni, ni + 1) for ni in range(lo, hi)] if segment_order else [(lo, hi)]
    for g_lo, g_hi in groups:
        narrow = g_hi == p.nt and p.n_i(p.nt - 1) < p.tn
        full = g_hi - g_lo - (1 if narrow else 0)
        for mi in range(p.mt):
            for kc in range(p.kt):
                words.append(isa.addr_a(p.a_offset(mi, kc)))
                rel.append(len(words))
                words.append(isa.addr_b(p.b_offset(kc, g_lo) - lo * p.b_panel))
                words.append(isa.addr_c(c_base + p.c_offset(kc, mi, g_lo)))
                words.append(isa.incr(b_inc=p.b_panel, c_inc=p.c_tile_stride(mi)))
                if full:
                    words.append(isa.shape(p.m_i(mi), p.tn, p.k_c(kc)))
                    if full > 1:
                        words.append(isa.repeat(full))
                    words.append(isa.gemm(isa.GEMM_INC_B | isa.GEMM_INC_C))
                if narrow:
                    words.append(isa.shape(p.m_i(mi), p.n_i(p.nt - 1), p.k_c(kc)))
                    words.append(isa.gemm(isa.GEMM_INC_B | isa.GEMM_INC_C))
    words.append(isa.end())
    return words, rel


def write_package(d: Path, version: int, shapes=SHAPES, drop_relocation: bool = False,
                  segment_order: bool = False) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    words: list[int] = []
    lines = []
    offset = 0
    for tid, (m, k, n, limit) in enumerate(shapes):
        p = plan_gemm(m, n, k)
        c_base = isa.align(p.a_bytes, 64)
        head = f'task {tid} {m} {n} {k} {p.tm} {p.tn} {p.tk} {p.a_bytes} {c_base} {p.c_bytes}'
        per = max(1, limit // p.b_panel) if version == 1 else p.nt
        runs = [(lo, min(lo + per, p.nt)) for lo in range(0, p.nt, per)]
        records = []
        for lo, hi in runs:
            prog, rel = encode(p, c_base, lo, hi, segment_order and version == 2)
            if drop_relocation:
                rel = rel[1:]
            records.append(f'{len(words)} {len(prog)} {offset + lo * p.b_panel} {(hi - lo) * p.b_panel} '
                           f'{len(rel)}' + ''.join(f' {r}' for r in rel))
            words += prog
        if version == 1:
            lines.append(f'{head} {len(runs)}')
            lines += [f'seg {r}' for r in records]
        else:
            lines.append(f'{head} {records[0]}')
        offset += p.b_bytes
    (d / 'programs.txt').write_text(f'npu-programs {version} 16 16 256 {len(words)} {len(shapes)}\n'
                                    + '\n'.join(lines) + '\n')
    (d / 'programs.bin').write_bytes(isa.pack(words))
    return d


def main_quiet(*args: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = sim.main(list(args))
    return code, out.getvalue()


class NpuJobTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def package(self, name: str, version: int, **kw) -> Path:
        return write_package(self.dir / name, version, **kw)

    def test_jobs_agree_with_isa_sim(self):
        for version in (1, 2):
            pkg = sim.read_package(self.package(f'v{version}', version))
            for task in pkg.tasks:
                for seg in task.segments:
                    mine = sim.run_program(list(pkg.words), seg, pkg.limits, delta=0).jobs
                    words = list(pkg.words[seg.word_offset:seg.word_offset + seg.length])
                    trace = isa_sim.run(words, np.zeros(1 << 20, np.uint8), pkg.limits, log_jobs=True)
                    self.assertEqual(mine, [(m | n << 16, k, a, b, c) for m, n, k, a, b, c in trace.jobs_log])

    def test_each_format_matches_the_layout_model(self):
        for version in (1, 2):
            pkg = sim.read_package(self.package(f'v{version}', version))
            self.assertEqual(pkg.format, version)
            report = sim.compare(pkg)
            self.assertTrue(report.ok, '\n'.join(report.failures))
            self.assertEqual(report.jobs, sum(t.plan.jobs for t in pkg.tasks))
            self.assertEqual(report.runs['program'], sum(len(t.segments) for t in pkg.tasks))
        self.assertEqual(report.runs['program'], len(SHAPES))

    def test_a_package_against_itself_passes(self):
        for version in (1, 2):
            path = str(self.package(f'v{version}', version))
            code, out = main_quiet(path, path, '--model')
            self.assertEqual(code, 0, out)
            self.assertIn(f'identical: {len(SHAPES)} tasks', out)

    def test_format_1_against_format_2(self):
        one = sim.read_package(self.package('v1', 1))
        two = sim.read_package(self.package('v2', 2))
        report = sim.compare(one, two, model=True)
        self.assertTrue(report.ok, '\n'.join(report.failures))
        multi = [t for t in one.tasks if len(t.segments) > 1]
        self.assertTrue(multi)
        self.assertEqual((report.rebased_tasks, report.rebased_jobs),
                         (len(multi), sum(t.plan.jobs for t in multi)))
        self.assertEqual(report.exact_tasks + report.rebased_tasks, len(SHAPES))
        self.assertEqual(report.exact_jobs + report.rebased_jobs, report.jobs)

    def test_a_whole_task_program_in_segment_order_fails(self):
        code, out = main_quiet(str(self.package('v1', 1)), str(self.package('bad', 2, segment_order=True)))
        self.assertEqual(code, 1, out)
        self.assertIn('whole-task layout model vs new', out)

    def test_an_unrelocated_addr_b_fails(self):
        code, out = main_quiet(str(self.package('norel', 2, drop_relocation=True)))
        self.assertEqual(code, 1, out)
        self.assertIn('not in the stage window', out)

    def test_tables_must_agree(self):
        code, out = main_quiet(str(self.package('v1', 1)), str(write_package(self.dir / 'short', 2, SHAPES[:-1])))
        self.assertEqual(code, 1)
        self.assertIn('records differ', out)


@unittest.skipUnless(os.environ.get('NPU_JOB_SIM_PACKAGE'), 'NPU_JOB_SIM_PACKAGE is not set')
class ExportedPackageTests(unittest.TestCase):
    def test_package(self):
        args = [os.environ['NPU_JOB_SIM_PACKAGE']]
        if os.environ.get('NPU_JOB_SIM_BASELINE'):
            args.insert(0, os.environ['NPU_JOB_SIM_BASELINE'])
        code, out = main_quiet(*args, '--model')
        self.assertEqual(code, 0, out)


if __name__ == '__main__':
    unittest.main()
