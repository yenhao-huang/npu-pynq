"""Job-sequence model of an npu package's ISA programs.

The npu counterpart of :mod:`src.test.model.rv_kernel_sim`. A package exported
for ``npu`` holds ISA words (``programs.bin``) and the table libnpu_rt reads
(``programs.txt``). The loader relocates every ADDR_B word listed in the table
by the distance from DATA_BASE to the stage window, then runs one program per
segment (format 1) or per task (format 2, issue #219: no segments, the whole B
staged) after copying its B block to the stage window
(``src/vendors/npu_pynq/driver/npu_rt``: ``load.cpp``, ``execute.cpp``,
``pynq.cpp``).

This module does the same without computing anything: it relocates the words
with a known distance, walks each program as the front end does (SHAPE,
ADDR_A/B/C, INCR, REPEAT, GEMM with its post-increments, END; the semantics
of ``src/test/model/isa_sim.py``) and records one *job* per GEMM:
``(M | N << 16, K, ADDR_A, ADDR_B, ADDR_C)``, the same shape as the risc_v_npu
jobs, with A and C relative to DATA_BASE and B relative to the stage window.
An ADDR_B the loader did not relocate is caught (it points below the window).

``python -m src.test.model.npu_job_sim OLD [NEW] [--model]`` compares like
``rv_kernel_sim``: identical jobs in order when a task runs as often in both;
a format-1 task of several segments against one format-2 program must issue
exactly the layout model of the whole task, and the same set of jobs as old
with old's ADDR_B moved into the whole-task block (the order differs: segment
first in format 1).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import sys

from src.test.model.rv_kernel_sim import Job, _diff, describe
from src.vendors.npu_pynq.spec import isa
from src.vendors.npu_pynq.spec.layout import GemmPlan

MASK = 0xFFFF_FFFF
#: Where the model puts the stage window relative to DATA_BASE (any value far
#: above every io buffer does); reported ADDR_B values have it subtracted.
STAGE_DELTA = 0x4000_0000
#: Blocks of the io buffer start on this boundary (C after A).
BLOCK_ALIGN = 64


class SimError(RuntimeError):
    """A program the front end would fault on, or that this model cannot run."""


@dataclass(frozen=True)
class Segment:
    word_offset: int
    length: int
    weight_offset: int
    b_bytes: int
    relocations: tuple[int, ...]


@dataclass(frozen=True)
class Task:
    id: int
    m: int
    n: int
    k: int
    tm: int
    tn: int
    tk: int
    a_bytes: int
    c_base: int
    c_bytes: int
    segments: tuple[Segment, ...]

    @property
    def plan(self) -> GemmPlan:
        return GemmPlan(self.m, self.n, self.k, self.tm, self.tn, self.tk)

    def shape(self) -> tuple[int, ...]:
        return (self.id, self.m, self.n, self.k, self.tm, self.tn, self.tk, self.a_bytes, self.c_base,
                self.c_bytes)

    @property
    def weight_offset(self) -> int:
        return self.segments[0].weight_offset

    @property
    def b_bytes(self) -> int:
        return sum(s.b_bytes for s in self.segments)

    def tiles(self, seg: Segment) -> tuple[int, int]:
        """The column tiles [ni_lo, ni_hi) a segment's B block holds."""
        panel = self.plan.b_panel
        lo = (seg.weight_offset - self.weight_offset) // panel
        return lo, lo + seg.b_bytes // panel


@dataclass(frozen=True)
class Package:
    path: Path
    format: int
    limits: isa.Limits
    words: tuple[int, ...]
    tasks: tuple[Task, ...]


def read_package(path: str | Path) -> Package:
    """``programs.txt`` and ``programs.bin``, read as libnpu_rt's load.cpp does.

    Format 1: ``task <id> <m> <n> <k> <tm> <tn> <tk> <a_bytes> <c_base>
    <c_bytes> <segments>``, then ``seg <word_offset> <length> <weight_offset>
    <b_bytes> <nrel> <rel>...`` per segment. Format 2: no seg lines; the task
    line ends ``<word_offset> <length> <weight_offset> <b_bytes> <nrel>
    <rel>...`` instead of ``<segments>``. Relocations are word indices from
    the program's first word (ADDR_B words). Format 3 (issue #228) adds
    ``<b_source>`` after ``<b_bytes>``; where B comes from does not change the
    jobs, so it is dropped and the package is read as format 2.
    """
    path = Path(path)
    lines = [line.split() for line in (path / 'programs.txt').read_text().splitlines() if line.strip()]
    head = lines[0] if lines else []
    if head[:1] != ['npu-programs'] or len(head) != 7:
        raise ValueError(f'{path}/programs.txt: unknown format')
    version = int(head[1])
    if version not in (1, 2, 3):
        raise ValueError(f'{path}/programs.txt: format {version}, only formats 1 to 3 are read')
    if version == 3:
        lines = [f[:14] + f[15:] if f[:1] == ['task'] else f for f in lines]
        version = 2
    rows, columns, max_k, nwords, count = (int(v) for v in head[2:])

    def segment(nums: list[int], where: str) -> Segment:
        if len(nums) < 5 or len(nums) != 5 + nums[4]:
            raise ValueError(f'{path}/programs.txt: {where}: bad program record')
        return Segment(nums[0], nums[1], nums[2], nums[3], tuple(nums[5:]))

    tasks: list[Task] = []
    body = iter(lines[1:])
    for index in range(count):
        f = next(body, None)
        if not f or f[0] != 'task' or int(f[1]) != index:
            raise ValueError(f'{path}/programs.txt: task {index} expected, got {f}')
        nums = [int(v) for v in f[1:]]
        if version == 1:
            if len(nums) != 11:
                raise ValueError(f'{path}/programs.txt: task {index}: bad task record')
            segs = []
            for _ in range(nums[10]):
                g = next(body, None)
                if not g or g[0] != 'seg':
                    raise ValueError(f'{path}/programs.txt: task {index}: seg expected, got {g}')
                segs.append(segment([int(v) for v in g[1:]], f'task {index}'))
        else:
            segs = [segment(nums[10:], f'task {index}')]
        tasks.append(Task(*nums[:10], tuple(segs)))
    if next(body, None) is not None:
        raise ValueError(f'{path}/programs.txt: trailing records')
    words = isa.unpack((path / 'programs.bin').read_bytes())
    if len(words) != nwords:
        raise ValueError(f'{path}/programs.bin: {len(words)} words, the table says {nwords}')
    return Package(path, version, isa.Limits(rows, columns, max_k), tuple(words), tuple(tasks))


def relocate(pkg: Package, delta: int = STAGE_DELTA) -> list[int]:
    """The words as the loader leaves them: each listed ADDR_B word + delta in
    its low 32 bits. A relocation that is not an ADDR_B word is an error."""
    words = list(pkg.words)
    for task in pkg.tasks:
        for seg in task.segments:
            for r in seg.relocations:
                at = seg.word_offset + r
                if not 0 <= r < seg.length or isa.decode(words[at]).opcode != isa.OP_ADDR_B:
                    raise SimError(f'task {task.id}: relocation {r} is not an ADDR_B word of its program')
                words[at] = (words[at] & ~MASK) | ((words[at] + delta) & MASK)
    return words


@dataclass
class Run:
    jobs: list[Job] = field(default_factory=list)
    instructions: int = 0


def run_program(words: list[int], seg: Segment, limits: isa.Limits, delta: int = STAGE_DELTA,
                budget: int = 1 << 26) -> Run:
    """Walk one program from ``seg.word_offset`` to its END, as isa_sim.run
    does, recording a job per GEMM (ADDR_B minus ``delta``)."""
    end = seg.word_offset + seg.length
    pc = seg.word_offset
    m = n = k = a = b = c = a_inc = b_inc = c_inc = 0
    run = Run()
    while True:
        if not seg.word_offset <= pc < end:
            raise SimError(f'pc {pc} ran past the program without END')
        if run.instructions >= budget:
            raise SimError('instruction budget exhausted')
        inst = isa.decode(words[pc])
        count = 1
        if inst.opcode == isa.OP_REPEAT:
            if pc + 1 >= end:
                raise SimError(f'pc {pc}: REPEAT is the last word')
            count = inst.fields()['count']
            pc += 1
            run.instructions += 1
            inst = isa.decode(words[pc])
        op, f = inst.opcode, inst.fields()
        for _ in range(count):
            run.instructions += 1
            if op in (isa.OP_NOP, isa.OP_FENCE):
                pass
            elif op == isa.OP_END:
                return run
            elif op == isa.OP_SHAPE:
                m, n, k = f['m'], f['n'], f['k']
            elif op == isa.OP_ADDR_A:
                a = f['offset']
            elif op == isa.OP_ADDR_B:
                b = f['offset']
            elif op == isa.OP_ADDR_C:
                c = f['offset']
            elif op == isa.OP_INCR:
                a_inc, b_inc, c_inc = f['a_inc'], f['b_inc'], f['c_inc']
            elif op == isa.OP_GEMM:
                if not (1 <= m <= limits.rows and 1 <= n <= limits.columns and 1 <= k <= limits.max_k):
                    raise SimError(f'pc {pc}: shape m={m} n={n} k={k} exceeds the limits')
                if (a | b | c) % isa.ALIGN:
                    raise SimError(f'pc {pc}: tile offset is not 8-byte aligned')
                if b < delta:
                    raise SimError(f'pc {pc}: ADDR_B {b:#x} is not in the stage window (not relocated?)')
                run.jobs.append((m | n << 16, k, a, (b - delta) & MASK, c))
                flags = f['flags']
                if flags & isa.GEMM_INC_A:
                    a = (a + a_inc) & MASK
                if flags & isa.GEMM_INC_B:
                    b = (b + b_inc) & MASK
                if flags & isa.GEMM_INC_C:
                    c = (c + c_inc) & MASK
            else:
                raise SimError(f'pc {pc}: illegal opcode {op:#04x}')
        pc += 1


def expected_jobs(task: Task, seg: Segment) -> list[Job]:
    """What spec/layout.py says a program issues: for each M tile, each K
    chunk, each of its column tiles; A from 0, C from c_base, B inside the
    staged block (tile ni_lo at 0; format 2: the whole task's B)."""
    p = task.plan
    lo, hi = task.tiles(seg)
    return [(p.m_i(mi) | p.n_i(ni) << 16, p.k_c(kc), p.a_offset(mi, kc),
             p.b_offset(kc, ni) - lo * p.b_panel, task.c_base + p.c_offset(kc, mi, ni))
            for mi in range(p.mt) for kc in range(p.kt) for ni in range(lo, hi)]


def check_table(task: Task) -> list[str]:
    p, problems = task.plan, []
    if task.a_bytes != p.a_bytes or task.c_bytes != p.c_bytes:
        problems.append('a_bytes/c_bytes disagree with spec/layout.py')
    if task.c_base != isa.align(task.a_bytes, BLOCK_ALIGN):
        problems.append('c_base disagrees with spec/layout.py')
    lo = 0
    for seg in task.segments:
        s_lo, s_hi = task.tiles(seg)
        if s_lo != lo or not s_lo < s_hi <= p.nt or seg.b_bytes != (s_hi - s_lo) * p.b_panel:
            problems.append(f'segment [{s_lo}, {s_hi}) breaks the column-tile cover')
        lo = s_hi
    if lo != p.nt:
        problems.append('segments do not cover every column tile')
    return problems


@dataclass
class Report:
    tasks: int = 0
    jobs: int = 0
    runs: dict[str, int] = field(default_factory=dict)
    instructions: dict[str, int] = field(default_factory=dict)
    exact_tasks: int = 0
    exact_jobs: int = 0
    rebased_tasks: int = 0
    rebased_jobs: int = 0
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


def _run_task(pkg: Package, words: list[int], task: Task, name: str, model: bool,
              report: Report) -> list[list[Job]] | None:
    runs = []
    if model:
        report.failures.extend(f'{name} task {task.id}: {p}' for p in check_table(task))
    for s, seg in enumerate(task.segments):
        lo, hi = task.tiles(seg)
        where = f'{name} task {task.id} seg {s} (m={task.m} n={task.n} k={task.k} ni=[{lo},{hi}))'
        adds = sum(isa.decode(words[seg.word_offset + i]).opcode == isa.OP_ADDR_B for i in range(seg.length))
        if adds != len(seg.relocations):
            report.failures.append(f'{where}: {adds} ADDR_B words, {len(seg.relocations)} relocations')
        try:
            run = run_program(words, seg, pkg.limits)
        except SimError as e:
            report.failures.append(f'{where}: {e}')
            return None
        report.runs[name] = report.runs.get(name, 0) + 1
        report.instructions[name] = report.instructions.get(name, 0) + run.instructions
        if model:
            d = _diff(expected_jobs(task, seg), run.jobs, 'layout model vs program', where, 0)
            if d:
                report.failures.append(d)
        runs.append(run.jobs)
    return runs


def compare(old: Package, new: Package | None = None, model: bool = False,
            tasks: list[int] | None = None) -> Report:
    """As :func:`src.test.model.rv_kernel_sim.compare`, for npu programs."""
    report = Report()
    model = model or new is None
    if new is not None:
        if old.limits != new.limits:
            report.failures.append('programs.txt headers disagree on rows/columns/max_k')
        records = lambda pkg: [t.shape() + (t.weight_offset, t.b_bytes) for t in pkg.tasks]   # noqa: E731
        if records(old) != records(new):
            first = next((f'task {i}: old {o} new {n}' for i, (o, n) in enumerate(zip(records(old), records(new)))
                          if o != n), f'{len(old.tasks)} vs {len(new.tasks)} tasks')
            report.failures.append(f'programs.txt task records differ ({first}; id m n k tm tn tk a_bytes '
                                   'c_base c_bytes weight_offset b_bytes)')
            return report
    try:
        old_words = relocate(old)
        new_words = relocate(new) if new is not None else []
    except SimError as e:
        report.failures.append(str(e))
        return report
    old_name = 'old' if new is not None else 'program'
    for t, task in enumerate(old.tasks):
        if tasks is not None and task.id not in tasks:
            continue
        report.tasks += 1
        a = _run_task(old, old_words, task, old_name, model, report)
        if a is None:
            continue
        count = sum(len(jobs) for jobs in a)
        report.jobs += count
        if new is None:
            continue
        other = new.tasks[t]
        b = _run_task(new, new_words, other, 'new', model, report)
        if b is None:
            continue
        where = f'task {task.id} (m={task.m} n={task.n} k={task.k}, {len(task.segments)} -> {len(other.segments)} runs)'
        if len(task.segments) == len(other.segments):
            d = _diff([j for jobs in a for j in jobs], [j for jobs in b for j in jobs], 'old vs new', where, 0)
            if not d:
                report.exact_tasks += 1
                report.exact_jobs += count
        elif len(other.segments) == 1:
            d = _diff(expected_jobs(other, other.segments[0]), b[0], 'whole-task layout model vs new', where, 0)
            if not d:
                panel = task.plan.b_panel
                merged = sorted((mn, kk, aa, bb + task.tiles(seg)[0] * panel, cc)
                                for seg, jobs in zip(task.segments, a) for mn, kk, aa, bb, cc in jobs)
                got = sorted(b[0])
                if merged != got:
                    missing = sorted(set(merged) - set(got))[:2]
                    extra = sorted(set(got) - set(merged))[:2]
                    d = (f'{where}: old jobs (ADDR_B in the whole-task block) are not the same set as new\'s: '
                         f'only in old {[describe(j, 0) for j in missing]}, '
                         f'only in new {[describe(j, 0) for j in extra]}')
            if not d:
                report.rebased_tasks += 1
                report.rebased_jobs += count
        else:
            d = f'{where}: cannot compare {len(task.segments)} runs with {len(other.segments)}'
        if d:
            report.failures.append(d)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog='python -m src.test.model.npu_job_sim', description=__doc__.split('\n')[0])
    ap.add_argument('old', help='package directory (programs.txt format 1 or 2, programs.bin)')
    ap.add_argument('new', nargs='?', help='package to compare against OLD')
    ap.add_argument('--model', action='store_true', help='also check both against the spec/layout.py job model')
    ap.add_argument('--task', type=int, action='append', help='only this task (repeatable)')
    ap.add_argument('--max-failures', type=int, default=3, help='failures printed in full')
    args = ap.parse_args(argv)
    try:
        old = read_package(args.old)
        new = read_package(args.new) if args.new else None
    except (OSError, ValueError) as e:
        print(f'cannot read package: {e}')
        print('FAIL')
        return 1
    report = compare(old, new, args.model, args.task)
    kind = 'old vs new' + (' + layout model' if args.model else '') if new else 'programs vs layout model'
    print(f'{kind}: {report.tasks} tasks, {report.jobs} jobs (A, C from DATA_BASE; B from the stage window)')
    for name, pkg in (('old', old), ('new', new)):
        if pkg is not None:
            label = name if new else 'program'
            print(f'  {label}: {pkg.path} format {pkg.format}, {report.runs.get(label, 0)} programs, '
                  f'{len(pkg.words)} words, {report.instructions.get(label, 0)} instructions executed')
    if new is not None:
        print(f'  identical: {report.exact_tasks} tasks, {report.exact_jobs} jobs; '
              f'segments merged (new = whole-task layout model, old = same jobs with ADDR_B '
              f'in the whole-task block, segment order): {report.rebased_tasks} tasks, {report.rebased_jobs} jobs')
    for failure in report.failures[:args.max_failures]:
        print(failure)
    if len(report.failures) > args.max_failures:
        print(f'... {len(report.failures) - args.max_failures} more failure(s)')
    print('PASS' if report.ok else f'FAIL ({len(report.failures)} failure(s))')
    return 0 if report.ok else 1


if __name__ == '__main__':
    sys.exit(main())
