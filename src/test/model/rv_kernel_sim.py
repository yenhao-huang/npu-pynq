"""Job-sequence model of a risc_v_npu package's RV32IMC kernel.

A package exported for ``risc_v_npu`` holds RV32IMC kernels
(``rv_programs.bin``) and the table librv_npu_rt reads (``rv_programs.txt``).
The driver places the image(s) in its code buffer, stages B and starts CVA6
(``src/vendors/risc_v_npu/driver/rv_npu_rt``: ``load.cpp``, ``execute.cpp``,
``pynq.cpp``). Formats 2 and 3 hold one parameterized kernel for every task:
before each run the driver writes a 64-byte parameter block at
``data_base`` (format 2: once per segment; format 3, issue #219: once per
task, the whole B staged). Format 4 (issue #219 round 3) holds one kernel per
GEMM shape, each in its own code slot, and no parameter block. This module
does the same on a small RV32IMC instruction-set model and records what the
kernel tells the matrix core: one *job* per DOORBELL write, the values of
SHAPE_MN, SHAPE_K, ADDR_A, ADDR_B and ADDR_C at that moment, and the code it
writes to DONE.

It works on the final artifact, not on the IR, so kernels built in different
ways (dev's hand-built loops, MLIR tiling, one kernel per shape) can be
compared on what matters: the job sequence of every task.

What is modelled
----------------

* The core: RV32I, M and C, machine mode, no interrupts; the CSRs are a plain
  register file (crt0.S writes ``mtvec`` only). ``ecall``, ``ebreak``,
  misaligned accesses and accesses the MMIO block answers with SLVERR trap to
  ``mtvec`` as CVA6 would, so crt0's handler reports ``DONE_TRAP``. An
  encoding outside RV32IMC, ``wfi``, or an access outside what is modelled
  stops the run with :class:`SimError` instead: the model cannot say what the
  hardware would do.
* Memory: the running kernel's code slot of ``align(mem_bytes, 64)`` bytes
  (the image, then zeros: .bss and the stack; format 4: the task's kernel's
  slot, after the slots of the kernels before it), and in formats 2 and 3 the
  parameter block at ``data_base``, read only. The kernel has no business with the rest of the
  data block (A, B and C go through the matrix core's DMA), so any other
  access is a :class:`SimError`.
* The MMIO window at ``MMIO_BASE`` (spec/abi.py): RW registers read back what
  was written (reset 0), DATA_BASE and PROG_LEN return the run's values,
  STATUS and FENCE return ``fence_value`` (0: nothing outstanding, no error),
  DOORBELL records a job, DONE ends the run. A read of a W register, a write
  of an R register or an unknown offset is SLVERR (a trap); a non-word access
  is a :class:`SimError`.

Command line
------------

``python -m src.test.model.rv_kernel_sim OLD [NEW] [--model]``

With one package, checks its jobs against :func:`expected_jobs`, the order
and addresses ``spec/layout.py`` gives (M tiles, then K chunks, then the
run's column tiles). With two, compares NEW's jobs with OLD's task by task
(see :func:`compare`; any of formats 2, 3 and 4 on either side), and with
``--model`` both against the layout model as well. Exit code 0 when
everything matches, 1 otherwise.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Callable

from src.vendors.risc_v_npu.spec import abi
from src.vendors.risc_v_npu.spec.layout import BLOCK_ALIGN, GemmPlan, align

MASK = 0xFFFF_FFFF
MMIO_BASE = abi.MMIO_BASE
MMIO_BYTES = abi.MMIO_BYTES
R = abi.MmioRegister
STATUS_ERROR = int(abi.MmioStatus.ERROR)
ERROR_CODE_SHIFT = abi.MMIO_STATUS_FIELDS['ERROR_CODE'][0]

#: Default load addresses: any 8-byte aligned DDR addresses do (the kernel is
#: position independent); both packages of a comparison use the same ones.
CODE_BASE = 0x0100_0000
DATA_BASE = 0x0800_0000

#: A job: SHAPE_MN, SHAPE_K, ADDR_A, ADDR_B, ADDR_C at a DOORBELL write.
Job = tuple[int, int, int, int, int]

# Trap causes (mcause) the model raises.
CAUSE_MISALIGNED_LOAD, CAUSE_LOAD_FAULT = 4, 5
CAUSE_MISALIGNED_STORE, CAUSE_STORE_FAULT = 6, 7
CAUSE_BREAKPOINT, CAUSE_ECALL_M = 3, 11
CSR_MSTATUS, CSR_MTVEC, CSR_MEPC, CSR_MCAUSE, CSR_MTVAL = 0x300, 0x305, 0x341, 0x342, 0x343


class SimError(RuntimeError):
    """The kernel did something this model does not cover."""


class _Trap(Exception):
    def __init__(self, cause: int, tval: int = 0) -> None:
        super().__init__(cause, tval)
        self.cause, self.tval = cause, tval


class _Halt(Exception):
    pass


def _sext(value: int, bits: int) -> int:
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


# ------------------------------------------------------ compressed expansion

def _i(imm: int, rs1: int, f3: int, rd: int, op: int) -> int:
    return ((imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op


def _s(imm: int, rs2: int, rs1: int, f3: int, op: int) -> int:
    return (((imm >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((imm & 31) << 7) | op


def _b(imm: int, rs2: int, rs1: int, f3: int) -> int:
    return ((((imm >> 12) & 1) << 31) | (((imm >> 5) & 0x3F) << 25) | (rs2 << 20) | (rs1 << 15)
            | (f3 << 12) | (((imm >> 1) & 0xF) << 8) | (((imm >> 11) & 1) << 7) | 0x63)


def _j(imm: int, rd: int) -> int:
    return ((((imm >> 20) & 1) << 31) | (((imm >> 1) & 0x3FF) << 21) | (((imm >> 11) & 1) << 20)
            | (((imm >> 12) & 0xFF) << 12) | (rd << 7) | 0x6F)


def _r(f7: int, rs2: int, rs1: int, f3: int, rd: int, op: int = 0x33) -> int:
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op


def _bits(v: int, hi: int, lo: int) -> int:
    return (v >> lo) & ((1 << (hi - lo + 1)) - 1)


def expand16(c: int) -> int:
    """The 32-bit RV32I/M instruction a 16-bit RV32C one stands for.

    Raises :class:`SimError` for an encoding that is illegal, reserved or not
    RV32C without F/D (c.flw and friends).
    """
    q, f3 = c & 3, c >> 13
    rd = _bits(c, 11, 7)
    rs2 = _bits(c, 6, 2)
    rdp, rs2p = 8 + _bits(c, 4, 2), 8 + _bits(c, 4, 2)
    rs1p = 8 + _bits(c, 9, 7)
    imm6 = _sext((_bits(c, 12, 12) << 5) | _bits(c, 6, 2), 6)
    if q == 0:
        if f3 == 0:
            imm = (_bits(c, 12, 11) << 4) | (_bits(c, 10, 7) << 6) | (_bits(c, 6, 6) << 2) | (_bits(c, 5, 5) << 3)
            if imm:
                return _i(imm, 2, 0, rdp, 0x13)                      # c.addi4spn
        elif f3 in (2, 6):
            imm = (_bits(c, 12, 10) << 3) | (_bits(c, 6, 6) << 2) | (_bits(c, 5, 5) << 6)
            if f3 == 2:
                return _i(imm, rs1p, 2, rdp, 0x03)                   # c.lw
            return _s(imm, rs2p, rs1p, 2, 0x23)                      # c.sw
    elif q == 1:
        if f3 == 0:
            return _i(imm6, rd, 0, rd, 0x13)                         # c.addi / c.nop
        if f3 in (1, 5):
            imm = _sext((_bits(c, 12, 12) << 11) | (_bits(c, 11, 11) << 4) | (_bits(c, 10, 9) << 8)
                        | (_bits(c, 8, 8) << 10) | (_bits(c, 7, 7) << 6) | (_bits(c, 6, 6) << 7)
                        | (_bits(c, 5, 3) << 1) | (_bits(c, 2, 2) << 5), 12)
            return _j(imm, 1 if f3 == 1 else 0)                      # c.jal / c.j
        if f3 == 2:
            return _i(imm6, 0, 0, rd, 0x13)                          # c.li
        if f3 == 3:
            if rd == 2:
                imm = _sext((_bits(c, 12, 12) << 9) | (_bits(c, 6, 6) << 4) | (_bits(c, 5, 5) << 6)
                            | (_bits(c, 4, 3) << 7) | (_bits(c, 2, 2) << 5), 10)
                if imm:
                    return _i(imm, 2, 0, 2, 0x13)                    # c.addi16sp
            elif imm6:
                return ((imm6 & 0xFFFFF) << 12) | (rd << 7) | 0x37   # c.lui
        elif f3 == 4:
            f2 = _bits(c, 11, 10)
            if f2 in (0, 1):
                if not _bits(c, 12, 12):                             # shamt[5] = 1 is RV64
                    return _i((0x400 if f2 else 0) | rs2, rs1p, 5, rs1p, 0x13)   # c.srli / c.srai
            elif f2 == 2:
                return _i(imm6, rs1p, 7, rs1p, 0x13)                 # c.andi
            elif not _bits(c, 12, 12):
                f7, f3r = [(0x20, 0), (0, 4), (0, 6), (0, 7)][_bits(c, 6, 5)]
                return _r(f7, rs2p, rs1p, f3r, rs1p)                 # c.sub/xor/or/and
        else:   # 6, 7
            imm = _sext((_bits(c, 12, 12) << 8) | (_bits(c, 11, 10) << 3) | (_bits(c, 6, 5) << 6)
                        | (_bits(c, 4, 3) << 1) | (_bits(c, 2, 2) << 5), 9)
            return _b(imm, 0, rs1p, 0 if f3 == 6 else 1)             # c.beqz / c.bnez
    else:
        if f3 == 0:
            if not _bits(c, 12, 12):
                return _i(rs2, rd, 1, rd, 0x13)                      # c.slli
        elif f3 == 2:
            if rd:
                imm = (_bits(c, 12, 12) << 5) | (_bits(c, 6, 4) << 2) | (_bits(c, 3, 2) << 6)
                return _i(imm, 2, 2, rd, 0x03)                       # c.lwsp
        elif f3 == 4:
            if not _bits(c, 12, 12):
                if rs2 == 0:
                    if rd:
                        return _i(0, rd, 0, 0, 0x67)                 # c.jr
                else:
                    return _r(0, rs2, 0, 0, rd)                      # c.mv
            elif rs2 == 0:
                if rd == 0:
                    return 0x0010_0073                               # c.ebreak
                return _i(0, rd, 0, 1, 0x67)                         # c.jalr
            else:
                return _r(0, rs2, rd, 0, rd)                         # c.add
        elif f3 == 6:
            imm = (_bits(c, 12, 9) << 2) | (_bits(c, 8, 7) << 6)
            return _s(imm, rs2, 2, 2, 0x23)                          # c.swsp
    raise SimError(f'illegal or unsupported compressed instruction {c:#06x}')


# ----------------------------------------------------------------- machine

@dataclass
class Run:
    """What one kernel run did."""

    jobs: list[Job] = field(default_factory=list)
    code: int | None = None            # the DONE code, None if it never wrote DONE
    steps: int = 0                     # instructions retired
    fence_reads: int = 0
    jobs_before_last_fence: int = 0    # jobs issued before the last FENCE read
    traps: list[tuple[int, int, int]] = field(default_factory=list)   # (cause, pc, tval)


class Machine:
    """One CVA6 run of a kernel image: reset state, then ``run``."""

    def __init__(self, image: bytes, mem_bytes: int, code_base: int, data_base: int,
                 params: bytes, prog_len: int, fence_value: int = 0) -> None:
        if code_base % 8 or data_base % 8:
            raise ValueError('load addresses must be 8-byte aligned')
        slot = max(8, align(mem_bytes, 64))
        if len(image) > slot:
            raise ValueError('image larger than its slot')
        self.mem = bytearray(image) + bytearray(slot - len(image))
        self.code_base, self.code_end = code_base, code_base + slot
        self.data_base = data_base
        self.params = bytes(params)
        if not (code_base + slot <= data_base or data_base + len(self.params) <= code_base):
            raise ValueError('code slot and parameter block overlap')
        self.prog_len = prog_len
        self.fence_value = fence_value & MASK
        self.x = [0] * 32
        self.csr: dict[int, int] = {}
        self.regs = {int(r): 0 for r in (R.SHAPE_MN, R.SHAPE_K, R.ADDR_A, R.ADDR_B, R.ADDR_C)}
        self.result = Run()
        self.cache: dict[int, Callable[[], int]] = {}

    # ---------------------------------------------------------------- memory
    def load(self, addr: int, size: int, signed: bool) -> int:
        if addr & (size - 1):
            raise _Trap(CAUSE_MISALIGNED_LOAD, addr)
        if self.code_base <= addr < self.code_end:
            i = addr - self.code_base
            v = int.from_bytes(self.mem[i:i + size], 'little')
        elif self.data_base <= addr < self.data_base + len(self.params):
            i = addr - self.data_base
            v = int.from_bytes(self.params[i:i + size], 'little')
        elif MMIO_BASE <= addr < MMIO_BASE + MMIO_BYTES:
            v = self.mmio_read(addr - MMIO_BASE, size)
        else:
            raise SimError(f'load of {size} bytes at {addr:#010x}: outside the code slot, the '
                           'parameter block and the MMIO window')
        return _sext(v, 8 * size) & MASK if signed else v

    def store(self, addr: int, size: int, value: int) -> None:
        if addr & (size - 1):
            raise _Trap(CAUSE_MISALIGNED_STORE, addr)
        value &= (1 << (8 * size)) - 1
        if self.code_base <= addr < self.code_end:
            i = addr - self.code_base
            self.mem[i:i + size] = value.to_bytes(size, 'little')
            for at in range(addr - 2, addr + size):    # instructions overlapping the store
                self.cache.pop(at, None)
        elif MMIO_BASE <= addr < MMIO_BASE + MMIO_BYTES:
            self.mmio_write(addr - MMIO_BASE, size, value)
        elif self.data_base <= addr < self.data_base + len(self.params):
            raise SimError(f'store to the parameter block at {addr:#010x}')
        else:
            raise SimError(f'store of {size} bytes at {addr:#010x}: outside the code slot and '
                           'the MMIO window')

    def mmio_read(self, off: int, size: int) -> int:
        if size != 4:
            raise SimError(f'MMIO read of {size} bytes at offset {off:#x}')
        if off in self.regs:
            return self.regs[off]
        if off == R.DATA_BASE:
            return self.data_base
        if off == R.PROG_LEN:
            return self.prog_len
        if off == R.FENCE:
            self.result.fence_reads += 1
            self.result.jobs_before_last_fence = len(self.result.jobs)
            return self.fence_value
        if off == R.STATUS:
            return self.fence_value
        raise _Trap(CAUSE_LOAD_FAULT, MMIO_BASE + off)    # W-only or unknown: SLVERR

    def mmio_write(self, off: int, size: int, value: int) -> None:
        if size != 4:
            raise SimError(f'MMIO write of {size} bytes at offset {off:#x}')
        if off in self.regs:
            self.regs[off] = value
        elif off == R.DOORBELL:
            r = self.regs
            self.result.jobs.append((r[R.SHAPE_MN], r[R.SHAPE_K], r[R.ADDR_A], r[R.ADDR_B], r[R.ADDR_C]))
        elif off == R.DONE:
            self.result.code = value & 0xFF
            raise _Halt
        else:
            raise _Trap(CAUSE_STORE_FAULT, MMIO_BASE + off)   # R-only or unknown: SLVERR

    def fetch16(self, pc: int) -> int:
        if not self.code_base <= pc <= self.code_end - 2:
            raise SimError(f'instruction fetch at {pc:#010x}, outside the code slot')
        i = pc - self.code_base
        return self.mem[i] | self.mem[i + 1] << 8

    # ------------------------------------------------------------------ run
    def run(self, budget: int) -> Run:
        pc = self.code_base
        cache, result = self.cache, self.result
        steps = 0
        try:
            while steps < budget:
                f = cache.get(pc)
                if f is None:
                    f = cache[pc] = self.decode(pc)
                steps += 1
                try:
                    pc = f()
                except _Trap as t:
                    pc = self.trap(pc, t)
            raise SimError(f'no DONE write within {budget} instructions (pc {pc:#010x})')
        except _Halt:
            result.steps = steps
            return result
        finally:
            result.steps = steps

    def trap(self, pc: int, t: _Trap) -> int:
        self.result.traps.append((t.cause, pc, t.tval))
        if len(self.result.traps) > 16:
            raise SimError('trap loop')
        self.csr[CSR_MEPC], self.csr[CSR_MCAUSE], self.csr[CSR_MTVAL] = pc, t.cause, t.tval
        return self.csr.get(CSR_MTVEC, 0) & ~3

    # --------------------------------------------------------------- decode
    def decode(self, pc: int) -> Callable[[], int]:
        lo = self.fetch16(pc)
        if lo & 3 == 3:
            return self.build(lo | self.fetch16(pc + 2) << 16, pc, 4)
        return self.build(expand16(lo), pc, 2)

    def build(self, ins: int, pc: int, size: int) -> Callable[[], int]:   # noqa: C901
        x = self.x
        op, rd, f3 = ins & 0x7F, (ins >> 7) & 31, (ins >> 12) & 7
        rs1, rs2, f7 = (ins >> 15) & 31, (ins >> 20) & 31, ins >> 25
        imm_i = _sext(ins >> 20, 12)
        nxt = (pc + size) & MASK

        def bad() -> SimError:
            return SimError(f'unsupported instruction {ins:#010x} at {pc:#010x}')

        if op in (0x37, 0x17):                                   # lui, auipc
            v = (ins & 0xFFFFF000) + (pc if op == 0x17 else 0) & MASK
            return _setter(x, rd, lambda: v, nxt)
        if op == 0x6F:                                           # jal
            target = (pc + _sext(((ins >> 11) & 0x100000) | (ins & 0xFF000) | ((ins >> 9) & 0x800)
                                 | ((ins >> 20) & 0x7FE), 21)) & MASK

            def jal() -> int:
                if rd:
                    x[rd] = nxt
                return target
            return jal
        if op == 0x67 and f3 == 0:                               # jalr
            def jalr() -> int:
                target = (x[rs1] + imm_i) & MASK & ~1
                if rd:
                    x[rd] = nxt
                return target
            return jalr
        if op == 0x63 and f3 not in (2, 3):                      # branches
            target = (pc + _sext(((ins >> 19) & 0x1000) | ((ins << 4) & 0x800) | ((ins >> 20) & 0x7E0)
                                 | ((ins >> 7) & 0x1E), 13)) & MASK
            cond = {0: lambda: x[rs1] == x[rs2], 1: lambda: x[rs1] != x[rs2],
                    4: lambda: _sext(x[rs1], 32) < _sext(x[rs2], 32),
                    5: lambda: _sext(x[rs1], 32) >= _sext(x[rs2], 32),
                    6: lambda: x[rs1] < x[rs2], 7: lambda: x[rs1] >= x[rs2]}[f3]

            def branch() -> int:
                return target if cond() else nxt
            return branch
        if op == 0x03 and f3 in (0, 1, 2, 4, 5):                 # loads
            sz, signed = {0: (1, True), 1: (2, True), 2: (4, False), 4: (1, False), 5: (2, False)}[f3]
            load = self.load

            def ld() -> int:
                v = load((x[rs1] + imm_i) & MASK, sz, signed)
                if rd:
                    x[rd] = v
                return nxt
            return ld
        if op == 0x23 and f3 in (0, 1, 2):                       # stores
            sz = 1 << f3
            imm = _sext(((ins >> 20) & 0xFE0) | ((ins >> 7) & 31), 12)
            store = self.store

            def st() -> int:
                store((x[rs1] + imm) & MASK, sz, x[rs2])
                return nxt
            return st
        if op == 0x13:                                           # OP-IMM
            if f3 == 1 and f7 == 0 or f3 == 5 and f7 in (0, 0x20):
                fn = _alu(f3, f7 == 0x20)
                return _setter(x, rd, lambda: fn(x[rs1], rs2), nxt)
            if f3 not in (1, 5):
                fn, b = _alu(f3, False), imm_i & MASK
                return _setter(x, rd, lambda: fn(x[rs1], b), nxt)
            raise bad()
        if op == 0x33:                                           # OP
            if f7 == 1:
                fn = _muldiv(f3)
            elif f7 == 0 or f7 == 0x20 and f3 in (0, 5):
                fn = _alu(f3, f7 == 0x20)
            else:
                raise bad()
            return _setter(x, rd, lambda: fn(x[rs1], x[rs2]), nxt)
        if op == 0x0F and f3 in (0, 1):                          # fence, fence.i
            return lambda: nxt
        if op == 0x73:
            if ins == 0x0000_0073 or ins == 0x0010_0073:         # ecall, ebreak
                cause = CAUSE_ECALL_M if ins == 0x73 else CAUSE_BREAKPOINT

                def raise_trap() -> int:
                    raise _Trap(cause, 0)
                return raise_trap
            if ins == 0x3020_0073:                               # mret
                return lambda: self.csr.get(CSR_MEPC, 0) & MASK
            if f3 in (1, 2, 3, 5, 6, 7):                         # csrr{w,s,c}[i]
                csr, csrs = ins >> 20, self.csr

                def csrop() -> int:
                    old = csrs.get(csr, 0)
                    src = x[rs1] if f3 < 4 else rs1
                    kind = f3 & 3
                    if kind == 1:
                        csrs[csr] = src
                    elif src:   # csrrs / csrrc with rs1 = x0 do not write
                        csrs[csr] = old | src if kind == 2 else old & ~src & MASK
                    if rd:
                        x[rd] = old
                    return nxt
                return csrop
        raise bad()


def _setter(x: list[int], rd: int, value: Callable[[], int], nxt: int) -> Callable[[], int]:
    if rd == 0:
        return lambda: nxt

    def set_rd() -> int:
        x[rd] = value() & MASK
        return nxt
    return set_rd


def _alu(f3: int, alt: bool) -> Callable[[int, int], int]:
    if f3 == 0:
        return (lambda a, b: a - b) if alt else (lambda a, b: a + b)
    if f3 == 1:
        return lambda a, b: a << (b & 31)
    if f3 == 2:
        return lambda a, b: int(_sext(a, 32) < _sext(b, 32))
    if f3 == 3:
        return lambda a, b: int(a < b)
    if f3 == 4:
        return lambda a, b: a ^ b
    if f3 == 5:
        return (lambda a, b: _sext(a, 32) >> (b & 31)) if alt else (lambda a, b: a >> (b & 31))
    if f3 == 6:
        return lambda a, b: a | b
    return lambda a, b: a & b


def _div(a: int, b: int) -> int:     # signed, truncating
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


def _muldiv(f3: int) -> Callable[[int, int], int]:
    s = lambda v: _sext(v, 32)   # noqa: E731
    return [
        lambda a, b: a * b,                                                    # mul
        lambda a, b: (s(a) * s(b)) >> 32,                                      # mulh
        lambda a, b: (s(a) * b) >> 32,                                         # mulhsu
        lambda a, b: (a * b) >> 32,                                            # mulhu
        lambda a, b: MASK if b == 0 else a if (a, b) == (0x8000_0000, MASK) else _div(s(a), s(b)),
        lambda a, b: MASK if b == 0 else a // b,                               # divu
        lambda a, b: a if b == 0 else 0 if (a, b) == (0x8000_0000, MASK) else s(a) - s(b) * _div(s(a), s(b)),
        lambda a, b: a if b == 0 else a % b,                                   # remu
    ][f3]


# ---------------------------------------------------------------- package

#: The parameter blocks of formats 2 (issue #206) and 3 (issue #219 round 2),
#: fixed here: format 4 has none, and spec/layout.py describes only the
#: current format. Both are 64 bytes at data_base, with A right after them.
FORMAT2_PARAM_NAMES = ('M', 'N', 'K', 'TM', 'TN', 'TK', 'MT', 'KT', 'NT', 'NI_LO', 'NI_HI',
                       'A_BASE', 'C_BASE', 'B_BASE', 'B_PANEL', 'C_PLANE')
FORMAT3_PARAM_NAMES = ('M', 'N', 'K', 'TM', 'TN', 'TK', 'MT', 'KT', 'NT',
                       'A_BASE', 'C_BASE', 'B_BASE', 'B_PANEL', 'C_PLANE')
FORMAT2_PARAM_BYTES = FORMAT3_PARAM_BYTES = 64
#: Code slots are this aligned in the driver's code buffer.
SLOT_ALIGN = 64


def a_base_of(version: int) -> int:
    """Where A starts in the data block: after the parameter block in formats
    2 and 3, at 0 in format 4."""
    return FORMAT2_PARAM_BYTES if version in (2, 3) else 0


@dataclass(frozen=True)
class Segment:
    """One kernel run: the column tiles [ni_lo, ni_hi) with their B block
    staged at b_base. Formats 3 and 4 have one per task, over every column tile."""

    ni_lo: int
    ni_hi: int
    weight_offset: int
    b_bytes: int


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
    b_base: int
    segments: tuple[Segment, ...]
    kernel: int = -1            # format 4: the index of the kernel this task runs

    @property
    def plan(self) -> GemmPlan:
        return GemmPlan(self.m, self.n, self.k, self.tm, self.tn, self.tk)

    def gemm(self) -> tuple[int, ...]:
        """The GEMM shape a format-4 kernel is specialized for (its dedupe key)."""
        return (self.m, self.n, self.k, self.tm, self.tn, self.tk)

    def record(self) -> tuple[int, ...]:
        """What every format's task line says, apart from where the data
        block puts C and B (A moved in format 4, so they move with it)."""
        return (self.id,) + self.gemm() + (self.a_bytes, self.c_bytes, self.weight_offset, self.b_bytes)

    @property
    def weight_offset(self) -> int:
        return self.segments[0].weight_offset

    @property
    def b_bytes(self) -> int:
        return sum(s.b_bytes for s in self.segments)


@dataclass(frozen=True)
class Kernel:
    """Format 4: one kernel image in rv_programs.bin and its code slot."""

    index: int
    offset: int       # into rv_programs.bin
    bin_bytes: int
    mem_bytes: int    # image, .bss and stack
    slot: int = 0     # offset of its code slot in the driver's code buffer


@dataclass(frozen=True)
class Package:
    path: Path
    format: int
    rows: int
    columns: int
    max_k: int
    bin_bytes: int    # formats 2 and 3: the one kernel; format 4: all images
    mem_bytes: int    # formats 2 and 3: the one kernel; format 4: the code buffer
    tasks: tuple[Task, ...]
    image: bytes
    kernels: tuple[Kernel, ...] = ()


def read_package(path: str | Path) -> Package:
    """``rv_programs.txt`` and the kernel image(s), read as load.cpp reads them.

    Formats 2 and 3 hold one kernel for every task, driven by a parameter
    block. Format 2: header ``rv-programs 2 <rows> <columns> <max_k>
    <bin_bytes> <mem_bytes> <count>``; ``task <id> <m> <n> <k> <tm> <tn> <tk>
    <a_bytes> <c_base> <c_bytes> <b_base> <segments>``, then one ``seg <ni_lo>
    <ni_hi> <weight_offset> <b_bytes>`` per segment. Format 3: the same header;
    no segments, ``<segments>`` replaced by ``<weight_offset> <b_bytes>``.

    Format 4 (issue #219 round 3) holds one kernel per GEMM shape and no
    parameter block: header ``rv-programs 4 <rows> <columns> <max_k>
    <kernel_count> <task_count>``; ``kernel <index> <offset> <bin_bytes>
    <mem_bytes>`` per kernel; ``task <id> <kernel> <m> <n> <k> <tm> <tn> <tk>
    <a_bytes> <c_base> <c_bytes> <b_base> <weight_offset> <b_bytes>``.
    Format 5 (issue #228) adds ``<b_source>`` at the end of the task line;
    where B comes from does not change the jobs, so it is dropped and the
    package is read as format 4.
    """
    path = Path(path)
    lines = [line.split() for line in (path / 'rv_programs.txt').read_text().splitlines() if line.strip()]
    head = lines[0] if lines else []
    if head[:1] != ['rv-programs'] or len(head) < 2:
        raise ValueError(f'{path}/rv_programs.txt: unknown format')
    version = int(head[1])
    if version == 5:
        lines = [f[:-1] if f[:1] == ['task'] else f for f in lines]
        version = 4
    if version not in (2, 3, 4) or len(head) != (7 if version == 4 else 8):
        raise ValueError(f'{path}/rv_programs.txt: format {head[1]} with {len(head)} header fields; '
                         'formats 2 to 5 are read')
    body = iter(lines[1:])
    blob = (path / 'rv_programs.bin').read_bytes()
    kernels: list[Kernel] = []
    if version == 4:
        rows, columns, max_k, kernel_count, count = (int(v) for v in head[2:])
        slot = 0
        for index in range(kernel_count):
            f = next(body, None)
            if not f or f[0] != 'kernel' or len(f) != 5 or int(f[1]) != index:
                raise ValueError(f'{path}/rv_programs.txt: kernel {index} expected, got {f}')
            _, offset, kb, km = (int(v) for v in f[1:])
            kernels.append(Kernel(index, offset, kb, km, slot))
            slot += align(km, SLOT_ALIGN)
        bin_bytes, mem_bytes = sum(k.bin_bytes for k in kernels), slot
    else:
        rows, columns, max_k, bin_bytes, mem_bytes, count = (int(v) for v in head[2:])
        if mem_bytes < bin_bytes or (count and not bin_bytes):
            raise ValueError(f'{path}/rv_programs.txt: bad header')
    tasks: list[Task] = []
    for index in range(count):
        f = next(body, None)
        size = {2: 13, 3: 14, 4: 15}[version]
        if not f or f[0] != 'task' or len(f) != size or int(f[1]) != index:
            raise ValueError(f'{path}/rv_programs.txt: task {index} expected, got {f}')
        nums = [int(v) for v in f[1:]]
        kernel = -1
        if version == 4:
            kernel = nums.pop(1)
        if version == 2:
            segs = []
            for _ in range(nums[11]):
                g = next(body, None)
                if not g or g[0] != 'seg' or len(g) != 5:
                    raise ValueError(f'{path}/rv_programs.txt: task {index}: seg expected, got {g}')
                segs.append(Segment(*(int(v) for v in g[1:])))
        else:
            nt = -(-nums[2] // nums[5])
            segs = [Segment(0, nt, nums[11], nums[12])]
        tasks.append(Task(*nums[:11], tuple(segs), kernel))
    if next(body, None) is not None:
        raise ValueError(f'{path}/rv_programs.txt: trailing records')
    if len(blob) < bin_bytes:
        raise ValueError(f'{path}/rv_programs.bin: {len(blob)} bytes, the table says {bin_bytes}')
    return Package(path, version, rows, columns, max_k, bin_bytes, mem_bytes, tuple(tasks),
                   blob if version == 4 else blob[:bin_bytes], tuple(kernels))


def check_kernels(pkg: Package) -> list[str]:
    """Format 4: the kernel table and the dedupe.

    Images are concatenated in index order, each padded to 8 bytes, with
    mem_bytes covering the image; every task names a kernel; tasks sharing a
    kernel have the same GEMM shape, different kernels different shapes, and
    kernels are numbered in first-use order."""
    if pkg.format != 4:
        return []
    problems = []
    at = 0
    for k in pkg.kernels:
        if k.offset != at or k.bin_bytes % 8 or not 0 < k.bin_bytes <= k.mem_bytes:
            problems.append(f'kernel {k.index}: offset {k.offset} bin_bytes {k.bin_bytes} mem_bytes '
                            f'{k.mem_bytes} (expected offset {at}, bin_bytes a multiple of 8 <= mem_bytes)')
        at = k.offset + k.bin_bytes
    if at != len(pkg.image):
        problems.append(f'rv_programs.bin has {len(pkg.image)} bytes, the kernels end at {at}')
    shape_of: dict[int, tuple[int, ...]] = {}
    kernel_of: dict[tuple[int, ...], int] = {}
    order: list[int] = []
    for task in pkg.tasks:
        if not 0 <= task.kernel < len(pkg.kernels):
            problems.append(f'task {task.id}: kernel {task.kernel} does not exist')
            continue
        shape = task.gemm()
        if shape_of.setdefault(task.kernel, shape) != shape:
            problems.append(f'task {task.id}: kernel {task.kernel} serves both {shape_of[task.kernel]} and {shape}')
        if kernel_of.setdefault(shape, task.kernel) != task.kernel:
            problems.append(f'task {task.id}: shape {shape} has kernels {kernel_of[shape]} and {task.kernel} '
                            '(not deduplicated)')
        if task.kernel not in order:
            order.append(task.kernel)
    if order != list(range(len(order))):
        problems.append(f'kernels are not numbered in first-use order: {order[:8]}...')
    if len(order) != len(pkg.kernels):
        problems.append(f'{len(pkg.kernels) - len(order)} kernel(s) no task uses')
    return problems


def param_block(task: Task, seg: Segment, version: int = 3) -> bytes:
    """The block execute.cpp ``writeParams`` writes at data_base before a run
    in formats 2 and 3 (format 4 writes none: empty)."""
    if version == 4:
        return b''
    p = task.plan
    v = {'M': p.m, 'N': p.n, 'K': p.k, 'TM': p.tm, 'TN': p.tn, 'TK': p.tk,
         'MT': p.mt, 'KT': p.kt, 'NT': p.nt, 'NI_LO': seg.ni_lo, 'NI_HI': seg.ni_hi,
         'A_BASE': a_base_of(version), 'C_BASE': task.c_base, 'B_BASE': task.b_base,
         'B_PANEL': p.b_panel, 'C_PLANE': p.c_plane_bytes()}
    names = FORMAT2_PARAM_NAMES if version == 2 else FORMAT3_PARAM_NAMES
    words = b''.join(v[name].to_bytes(4, 'little', signed=True) for name in names)
    return words + bytes(FORMAT2_PARAM_BYTES - len(words))


def run_segment(pkg: Package, task: Task, seg: Segment, code_base: int = CODE_BASE,
                data_base: int = DATA_BASE, fence_value: int = 0) -> Run:
    """Run a kernel once, as pynqRun does after the driver staged ``seg``'s B.

    Formats 2 and 3: the package's one kernel at ``code_base``, with the
    parameter block at ``data_base``. Format 4: the task's kernel in its own
    slot (``code_base`` + the slots before it), PROG_LEN its words, and no
    parameter block, so the kernel may read nothing of the data block."""
    p = task.plan
    jobs = p.mt * p.kt * (seg.ni_hi - seg.ni_lo)
    if pkg.format == 4:
        k = pkg.kernels[task.kernel]
        image, mem_bytes, base, prog_len = (pkg.image[k.offset:k.offset + k.bin_bytes], k.mem_bytes,
                                            code_base + k.slot, k.bin_bytes // 8)
    else:
        image, mem_bytes, base, prog_len = pkg.image, pkg.mem_bytes, code_base, (pkg.bin_bytes + 7) // 8
    machine = Machine(image, mem_bytes, base, data_base, param_block(task, seg, pkg.format), prog_len,
                      fence_value)
    return machine.run(budget=10_000 + 200 * jobs)


def expected_jobs(task: Task, seg: Segment, data_base: int = DATA_BASE, a_base: int = FORMAT2_PARAM_BYTES) -> list[Job]:
    """The jobs spec/layout.py says a run issues: for each M tile, each K
    chunk, each of the run's column tiles; A, B and C at the layout's
    offsets, B inside the run's staged block (formats 3 and 4: the whole
    task's B, ``b_base + b_offset(kc, ni)``)."""
    p = task.plan
    a0, c0 = data_base + a_base, data_base + task.c_base
    b0 = data_base + task.b_base - seg.ni_lo * p.b_panel
    jobs = []
    for mi in range(p.mt):
        for kc in range(p.kt):
            for ni in range(seg.ni_lo, seg.ni_hi):
                jobs.append((p.m_i(mi) | p.n_i(ni) << 16, p.k_c(kc), a0 + p.a_offset(mi, kc),
                             b0 + p.b_offset(kc, ni), c0 + p.c_offset(kc, mi, ni)))
    return jobs


def check_table(task: Task, version: int) -> list[str]:
    """What a task line must satisfy for the layout model to apply."""
    p, problems = task.plan, []
    a_base = a_base_of(version)
    if task.a_bytes != p.a_bytes or task.c_bytes != p.c_bytes:
        problems.append('a_bytes/c_bytes disagree with spec/layout.py')
    if task.c_base != align(a_base + task.a_bytes, BLOCK_ALIGN) or \
            task.b_base != align(task.c_base + task.c_bytes, BLOCK_ALIGN):
        problems.append('c_base/b_base disagree with spec/layout.py data_layout')
    lo = 0
    for s in task.segments:
        if s.ni_lo != lo or not s.ni_lo < s.ni_hi <= p.nt or s.b_bytes != (s.ni_hi - s.ni_lo) * p.b_panel \
                or s.weight_offset != task.weight_offset + s.ni_lo * p.b_panel:
            problems.append(f'segment [{s.ni_lo}, {s.ni_hi}) breaks the column-tile cover')
        lo = s.ni_hi
    if lo != p.nt:
        problems.append('segments do not cover every column tile')
    return problems


# ------------------------------------------------------------- comparison

def describe(job: Job | None, data_base: int, relative: bool = False) -> str:
    """A job for a message: addresses as offsets from data_base, or (for
    :func:`relative` jobs) from the task's A, B and C bases."""
    if job is None:
        return '(none)'
    mn, k, a, b, c = job
    if relative:
        return f'M={mn & 0xFFFF} N={mn >> 16} K={k} A=a+{a:#x} B=b+{b:#x} C=c+{c:#x}'
    return f'M={mn & 0xFFFF} N={mn >> 16} K={k} A=db+{a - data_base:#x} B=db+{b - data_base:#x} C=db+{c - data_base:#x}'


def relative(pkg: Package, task: Task, jobs: list[Job], data_base: int) -> list[Job]:
    """ADDR_A, ADDR_B and ADDR_C as offsets from the task's own A, B and C
    bases (data_base + a_base, b_base, c_base of its format), so packages
    whose data blocks are laid out differently compare on the tiles a job
    touches. ADDR_B stays inside the run's staged block (format 2: the
    segment's)."""
    a0, b0, c0 = data_base + a_base_of(pkg.format), data_base + task.b_base, data_base + task.c_base
    return [(mn, k, (a - a0) & MASK, (b - b0) & MASK, (c - c0) & MASK) for mn, k, a, b, c in jobs]


@dataclass
class Report:
    tasks: int = 0
    runs: dict[str, int] = field(default_factory=dict)       # kernel runs per side
    jobs: int = 0
    exact_tasks: int = 0          # old vs new: every job identical, in order (addresses relative)
    exact_jobs: int = 0
    rebased_tasks: int = 0        # old vs new: segmented old against one whole-task run (see compare)
    rebased_jobs: int = 0
    steps: dict[str, int] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


def _diff(want: list[Job], got: list[Job], label: str, where: str, data_base: int,
          rel: bool = False) -> str | None:
    if want == got:
        return None
    i = next((j for j, (w, g) in enumerate(zip(want, got)) if w != g), min(len(want), len(got)))
    lines = [f'{where}: first job mismatch at job {i} ({len(want)} vs {len(got)} jobs, {label})']
    for j in range(max(0, i - 2), i + 2):
        w = want[j] if j < len(want) else None
        g = got[j] if j < len(got) else None
        mark = '>>' if j == i else '  '
        lines.append(f'  {mark} job {j}')
        lines.append(f'       want {describe(w, data_base, rel)}')
        lines.append(f'       got  {describe(g, data_base, rel)}')
    return '\n'.join(lines)


def _run_task(pkg: Package, task: Task, name: str, model: bool, code_base: int, data_base: int,
              report: Report) -> list[list[Job]] | None:
    """Every run of ``task`` (one per segment in format 2), checked on its own
    (DONE 0, all jobs fenced, and with ``model`` the layout model); returns
    each run's jobs, None if a run failed to complete."""
    runs: list[list[Job]] = []
    if model:
        report.failures.extend(f'{name} task {task.id}: {p}' for p in check_table(task, pkg.format))
    for s, seg in enumerate(task.segments):
        where = (f'{name} task {task.id} seg {s} (m={task.m} n={task.n} k={task.k} '
                 f'ni=[{seg.ni_lo},{seg.ni_hi})' + (f' kernel {task.kernel}' if pkg.format == 4 else '') + ')')
        try:
            run = run_segment(pkg, task, seg, code_base, data_base)
        except SimError as e:
            report.failures.append(f'{where}: {e}')
            return None
        report.steps[name] = report.steps.get(name, 0) + run.steps
        report.runs[name] = report.runs.get(name, 0) + 1
        if run.code != 0:
            report.failures.append(f'{where}: DONE code {run.code:#x} (traps {run.traps})')
        if run.fence_reads == 0 or run.jobs_before_last_fence != len(run.jobs):
            report.failures.append(f'{where}: {len(run.jobs) - run.jobs_before_last_fence} job(s) after '
                                   f'the last FENCE read ({run.fence_reads} reads)')
        if model:
            d = _diff(expected_jobs(task, seg, data_base, a_base_of(pkg.format)), run.jobs,
                      'layout model vs kernel', where, data_base)
            if d:
                report.failures.append(d)
        runs.append(run.jobs)
    return runs


def compare(old: Package, new: Package | None = None, model: bool = False,
            code_base: int = CODE_BASE, data_base: int = DATA_BASE,
            tasks: list[int] | None = None) -> Report:
    """Run every task of ``old`` (each of its segments in format 2) and compare
    its jobs with ``new``'s for the same task.

    Addresses are compared relative to each package's own data layout
    (:func:`relative`: ADDR_A from A's base, ADDR_B from b_base, ADDR_C from
    c_base), since format 4 moved A from 64 to 0 and C and B with it; the
    layout-model check of each run stays absolute, against its own format.

    When both run a task the same number of times (one segment, or the same
    format), the jobs, concatenated in run order, must be identical. A format-2
    task of several segments against one run (formats 3 and 4, issue #219)
    cannot be: format 2 staged B one segment at a time, so ADDR_B differs, and
    it ran segment by segment, so the order differs (segment, then M tile, K
    chunk, column tile, against M tile, K chunk, column tile). There the new
    run must be exactly the layout model of the whole task (order, ADDR_B into
    one whole-task B block, every other field), and old's jobs, with ADDR_B
    moved into that block, must be the same set as new's. With ``model``
    (always, without ``new``) every run is also checked against
    :func:`expected_jobs`; format 4's kernel table and dedupe always are
    (:func:`check_kernels`)."""
    report = Report()
    model = model or new is None
    for name, pkg in (('old' if new is not None else 'kernel', old), ('new', new)):
        if pkg is not None:
            report.failures.extend(f'{name}: {p}' for p in check_kernels(pkg))
    if new is not None:
        if (old.rows, old.columns, old.max_k) != (new.rows, new.columns, new.max_k):
            report.failures.append('rv_programs.txt headers disagree on rows/columns/max_k')
        records = lambda pkg: [t.record() for t in pkg.tasks]   # noqa: E731
        if records(old) != records(new):
            first = next((f'task {i}: old {o} new {n}' for i, (o, n) in enumerate(zip(records(old), records(new)))
                          if o != n), f'{len(old.tasks)} vs {len(new.tasks)} tasks')
            report.failures.append(f'rv_programs.txt task records differ ({first}; id m n k tm tn tk '
                                   'a_bytes c_bytes weight_offset b_bytes)')
            return report
        if old.format == new.format and [t.segments for t in old.tasks] != [t.segments for t in new.tasks]:
            report.failures.append('rv_programs.txt segment records differ')
            return report
    old_name = 'old' if new is not None else 'kernel'
    for t, task in enumerate(old.tasks):
        if tasks is not None and task.id not in tasks:
            continue
        report.tasks += 1
        a = _run_task(old, task, old_name, model, code_base, data_base, report)
        if a is None:
            continue
        count = sum(len(jobs) for jobs in a)
        report.jobs += count
        if new is None:
            continue
        other = new.tasks[t]
        b = _run_task(new, other, 'new', model, code_base, data_base, report)
        if b is None:
            continue
        ra = [relative(old, task, jobs, data_base) for jobs in a]
        rb = [relative(new, other, jobs, data_base) for jobs in b]
        where = f'task {task.id} (m={task.m} n={task.n} k={task.k}, {len(task.segments)} -> {len(other.segments)} runs)'
        if len(task.segments) == len(other.segments):
            d = _diff([j for jobs in ra for j in jobs], [j for jobs in rb for j in jobs],
                      'old vs new, addresses relative to A/B/C bases', where, data_base, True)
            if not d:
                report.exact_tasks += 1
                report.exact_jobs += count
        elif len(other.segments) == 1 and new.format in (3, 4):
            d = _diff(expected_jobs(other, other.segments[0], data_base, a_base_of(new.format)), b[0],
                      'whole-task layout model vs new', where, data_base)
            if not d:
                panel = task.plan.b_panel
                merged = sorted((mn, k, aa, bb + seg.ni_lo * panel, cc)
                                for seg, jobs in zip(task.segments, ra) for mn, k, aa, bb, cc in jobs)
                got = sorted(rb[0])
                if merged != got:
                    missing = sorted(set(merged) - set(got))[:2]
                    extra = sorted(set(got) - set(merged))[:2]
                    d = (f'{where}: old jobs (ADDR_B in the whole-task block) are not the same set as new\'s: '
                         f'only in old {[describe(j, 0, True) for j in missing]}, '
                         f'only in new {[describe(j, 0, True) for j in extra]}')
            if not d:
                report.rebased_tasks += 1
                report.rebased_jobs += count
        else:
            d = f'{where}: cannot compare {len(task.segments)} runs with {len(other.segments)}'
        if d:
            report.failures.append(d)
    if new is not None and old.tasks:
        report.failures.extend(fault_path(old) + fault_path(new, 'new'))
    elif old.tasks:
        report.failures.extend(fault_path(old, old_name))
    return report


def fault_path(pkg: Package, name: str = 'old', code_base: int = CODE_BASE,
               data_base: int = DATA_BASE) -> list[str]:
    """The kernel must return a latched fault's code: FENCE answers with ERROR
    set and code AXI_READ, on the package's smallest run (format 4: and on
    every kernel's smallest run, since each kernel carries its own exit)."""
    runs = [(t, s) for t in pkg.tasks for s in t.segments]
    size = lambda ts: ts[0].plan.mt * ts[0].plan.kt * (ts[1].ni_hi - ts[1].ni_lo)   # noqa: E731
    if pkg.format == 4:
        smallest: dict[int, tuple[Task, Segment]] = {}
        for ts in runs:
            if ts[0].kernel not in smallest or size(ts) < size(smallest[ts[0].kernel]):
                smallest[ts[0].kernel] = ts
        picks = list(smallest.values())
    else:
        picks = [min(runs, key=size)]
    code = int(abi.MmioError.AXI_READ)
    fence = STATUS_ERROR | code << ERROR_CODE_SHIFT
    out = []
    for task, seg in picks:
        try:
            run = run_segment(pkg, task, seg, code_base, data_base, fence_value=fence)
        except SimError as e:
            out.append(f'fault path (task {task.id}): {name} kernel: {e}')
            continue
        if run.code != code:
            out.append(f'fault path (task {task.id}): {name} kernel returned {run.code}, expected {code:#x}')
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog='python -m src.test.model.rv_kernel_sim', description=__doc__.split('\n')[0])
    ap.add_argument('old', help='package directory (rv_programs.txt format 2, 3 or 4, rv_programs.bin)')
    ap.add_argument('new', nargs='?', help='package to compare against OLD')
    ap.add_argument('--model', action='store_true', help='also check both against the spec/layout.py job model')
    ap.add_argument('--task', type=int, action='append', help='only this task (repeatable)')
    ap.add_argument('--code-base', type=lambda v: int(v, 0), default=CODE_BASE)
    ap.add_argument('--data-base', type=lambda v: int(v, 0), default=DATA_BASE)
    ap.add_argument('--max-failures', type=int, default=3, help='failures printed in full')
    args = ap.parse_args(argv)
    try:
        old = read_package(args.old)
        new = read_package(args.new) if args.new else None
    except (OSError, ValueError) as e:
        print(f'cannot read package: {e}')
        print('FAIL')
        return 1
    report = compare(old, new, args.model, args.code_base, args.data_base, args.task)
    kind = 'old vs new' + (' + layout model' if args.model else '') if new else 'kernel vs layout model'
    print(f'{kind}: {report.tasks} tasks, {report.jobs} jobs')
    for name, pkg in (('old', old), ('new', new)):
        if pkg is not None:
            label = name if new else 'kernel'
            kernels = f'{len(pkg.kernels)} kernels, ' if pkg.format == 4 else ''
            print(f'  {label}: {pkg.path} format {pkg.format}, {kernels}{report.runs.get(label, 0)} runs, '
                  f'bin_bytes={pkg.bin_bytes} mem_bytes={pkg.mem_bytes} instructions={report.steps.get(label, 0)}')
    if new is not None:
        print(f'  identical (addresses relative to each task\'s A/B/C bases): {report.exact_tasks} tasks, '
              f'{report.exact_jobs} jobs; segments merged (new = whole-task layout model, old = same jobs with '
              f'ADDR_B in the whole-task block, segment order): {report.rebased_tasks} tasks, '
              f'{report.rebased_jobs} jobs')
    for failure in report.failures[:args.max_failures]:
        print(failure)
    if len(report.failures) > args.max_failures:
        print(f'... {len(report.failures) - args.max_failures} more failure(s)')
    print('PASS' if report.ok else f'FAIL ({len(report.failures)} failure(s))')
    return 0 if report.ok else 1


if __name__ == '__main__':
    sys.exit(main())
