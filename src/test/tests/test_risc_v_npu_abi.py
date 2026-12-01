"""The risc_v_npu vendor (CVA6 scalar core): spec, generated header, driver and runtime.

spec/abi.py is checked against the RTL that implements it
(scalar_core/cva6/cva6_npu_mmio.sv, cva6_config.sv, csr/csr.sv), the checked-in
spec/mmio.h against its generator, librv_npu_rt's register constants against
the spec, and the copied layout against npu_pynq's. Since issue #219 each
kernel has its task's shape and offsets built in, so there is no parameter
block anywhere (layout, header or driver). The driver test at the end builds
librv_npu_rt and runs it against a fake CSR window; it needs Linux and a C++
compiler and is skipped elsewhere.
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from src.vendors.risc_v_npu.spec import abi, layout

ROOT = Path(__file__).resolve().parents[3]
# The header generator is compile-time code: it lives with the device under
# src/export/backend/delegates/ and reads the vendor's spec (export -> vendors).
GENERATOR = ROOT / 'src/export/backend/delegates/risc_v_npu/spec/gen_mmio_header.py'
_spec = importlib.util.spec_from_file_location('_rv_npu_gen_mmio_header', GENERATOR)
_generator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_generator)
HEADER, render = _generator.HEADER, _generator.render
CVA6 = ROOT / 'src/hw/rtl/npu_accelerator/scalar_core/cva6'
CSR = ROOT / 'src/hw/rtl/npu_accelerator/csr/csr.sv'
DRIVER = ROOT / 'src/vendors/risc_v_npu/driver/rv_npu_rt'


def _block(text: str, start: str) -> str:
    """The text of the first ``case (...)`` block starting at ``start``."""
    begin = text.index(start)
    return text[begin:text.index('endcase', begin)]


class MmioAgainstRtlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rtl = (CVA6 / 'cva6_npu_mmio.sv').read_text(encoding='utf-8')

    def test_register_offsets_match_the_rtl(self) -> None:
        # REG_* are word indices (address bits [11:2]).
        found = {name: int(value, 16) * 4 for name, value in
                 re.findall(r"localparam logic \[9:0\] REG_(\w+)\s*=\s*10'h([0-9A-Fa-f]+);", self.rtl)}
        self.assertEqual(found, {r.name: r.value for r in abi.MmioRegister})

    def test_the_contract_offsets(self) -> None:
        self.assertEqual(abi.MMIO_BASE, 0x4000_0000)
        self.assertEqual(abi.MMIO_BYTES, 0x1000)
        self.assertEqual({r.name: r.value for r in abi.MmioRegister}, {
            'SHAPE_MN': 0x00, 'SHAPE_K': 0x04, 'ADDR_A': 0x08, 'ADDR_B': 0x0C, 'ADDR_C': 0x10,
            'DOORBELL': 0x14, 'STATUS': 0x18, 'FENCE': 0x1C, 'DONE': 0x20, 'DATA_BASE': 0x24,
            'PROG_LEN': 0x28})

    def test_error_codes_match_the_rtl(self) -> None:
        found = {name: int(value, 16) for name, value in
                 re.findall(r"localparam logic \[7:0\] ERR_(\w+)\s*=\s*8'h([0-9A-Fa-f]+);", self.rtl)}
        self.assertEqual(found, {e.name: e.value for e in abi.MmioError})

    def test_error_codes_are_the_custom_cores(self) -> None:
        from src.vendors.npu_pynq.spec import isa
        for code in abi.MmioError:
            self.assertEqual(getattr(isa, f'ERR_{code.name}'), code.value)
        codes = {c.value for c in abi.MmioError} | {c.value for c in abi.ErrorCode}
        self.assertNotIn(abi.DoneCode.TRAP, codes)
        self.assertNotIn(abi.DoneCode.TRAP, (0xFD, 0xFE, 0xFF))   # librv_npu_rt's own codes

    def test_access_types_match_the_rtl(self) -> None:
        writes = set(re.findall(r'^\s*REG_(\w+):', _block(self.rtl, 'case (w_reg)'), re.M))
        reads = set(re.findall(r'^\s*REG_(\w+)[:,]', _block(self.rtl, 'case (r_reg)'), re.M))
        for reg, access in abi.MMIO_ACCESS.items():
            with self.subTest(register=reg.name):
                self.assertEqual(reg.name in reads, 'R' in access)
                self.assertEqual(reg.name in writes, 'W' in access)
        self.assertEqual(set(abi.MMIO_ACCESS), set(abi.MmioRegister))

    def test_status_layout_matches_the_rtl(self) -> None:
        concat = re.search(r'status_word\s*=\s*\{([^}]*)\};', self.rtl).group(1)
        widths = {'outstanding': 8, 'error_code_latched': 8, 'error_latched': 1, 'busy': 1}
        for name, width in widths.items():   # the declared widths
            if width > 1:
                self.assertRegex(self.rtl, rf'logic \[{width - 1}:0\]\s+[\w, ]*\b{name}\b')
        fields, bit = {}, 0
        for item in reversed([part.strip() for part in concat.split(',')]):
            constant = re.fullmatch(r"(\d+)'d0", item)
            width = int(constant.group(1)) if constant else widths[item]
            fields[item] = (bit, width)
            bit += width
        self.assertEqual(bit, 32)
        self.assertEqual(fields['busy'], (abi.MmioStatus.BUSY.bit_length() - 1, 1))
        self.assertEqual(fields['error_latched'], (abi.MmioStatus.ERROR.bit_length() - 1, 1))
        self.assertEqual(fields['error_code_latched'], abi.MMIO_STATUS_FIELDS['ERROR_CODE'])
        self.assertEqual(fields['outstanding'], abi.MMIO_STATUS_FIELDS['OUTSTANDING'])

    def test_shape_and_done_fields_match_the_rtl(self) -> None:
        self.assertIn('{shape_n, shape_m}', self.rtl)          # M [15:0], N [31:16]
        self.assertIn("shape_k <= w_merged_k[15:0]", self.rtl)
        self.assertIn("done_code <= w_data[7:0]", self.rtl)
        self.assertEqual(abi.MMIO_SHAPE_FIELDS['M'][1:], (0, 16))
        self.assertEqual(abi.MMIO_SHAPE_FIELDS['N'][1:], (16, 16))
        self.assertEqual(abi.MMIO_SHAPE_FIELDS['K'][1:], (0, 16))
        self.assertEqual(abi.MMIO_DONE_CODE, (0, 8))
        self.assertIn("addr_a[2:0] == 3'd0", self.rtl)
        self.assertEqual(abi.MMIO_OPERAND_ALIGN, 8)

    def test_address_map_matches_cva6_config(self) -> None:
        cfg = (CVA6 / 'cva6_config.sv').read_text(encoding='utf-8')
        found = {name: int(value.replace('_', ''), 16) for name, value in
                 re.findall(r"localparam logic \[63:0\] (Npu\w+)\s*=\s*64'h([0-9A-Fa-f_]+);", cfg)}
        self.assertEqual(found, {'NpuDdrBase': abi.DDR_BASE, 'NpuDdrLength': abi.DDR_BYTES,
                                 'NpuMmioBase': abi.MMIO_BASE, 'NpuMmioLength': abi.MMIO_BYTES})
        self.assertTrue(abi.in_ddr_window(0x1FFF_FFF8, 8))
        self.assertFalse(abi.in_ddr_window(0x1FFF_FFF8, 16))


class CsrTests(unittest.TestCase):
    def test_capability_bit_7(self) -> None:
        self.assertEqual(abi.Capability.RISCV_SCALAR_CORE, 1 << 7)
        self.assertTrue(abi.REQUIRED_CAPABILITIES & abi.Capability.RISCV_SCALAR_CORE)
        cva6 = 0x7B | (1 << 7)
        self.assertEqual(abi.negotiate_abi(abi.ABI_MAGIC, 0x00020000, cva6), abi.AbiVersion(2, 0))
        with self.assertRaises(abi.AbiCompatibilityError):   # a CUSTOM overlay
            abi.negotiate_abi(abi.ABI_MAGIC, 0x00020000, 0x7B)

    def test_csr_sv_reports_bit_7_for_cva6(self) -> None:
        regs = CSR.read_text(encoding='utf-8')
        match = re.search(r"CAP_SCALAR_CVA6\s*=\s*32'h([0-9A-Fa-f_]+)", regs)
        if match is None:
            self.skipTest('csr.sv does not define CAP_SCALAR_CVA6 yet')
        self.assertEqual(int(match.group(1).replace('_', ''), 16), abi.Capability.RISCV_SCALAR_CORE)
        base = int(re.search(r"ABI_CAPABILITIES = 32'h([0-9a-fA-F]+)", regs).group(1), 16)
        self.assertEqual(base & abi.Capability.RISCV_SCALAR_CORE, 0)   # CUSTOM keeps 0x7b
        missing = (abi.REQUIRED_CAPABILITIES & ~abi.Capability.RISCV_SCALAR_CORE) & ~base
        self.assertEqual(missing, 0)

    def test_the_csr_map_is_npu_pynqs(self) -> None:
        from src.vendors.npu_pynq.spec import abi as npu
        for name in ('Register', 'IsaRegister', 'IsaStatus', 'Status', 'Control', 'ErrorCode'):
            with self.subTest(enum=name):
                self.assertEqual({m.name: m.value for m in getattr(abi, name)},
                                 {m.name: m.value for m in getattr(npu, name)})
        for name in ('ABI_MAGIC', 'ABI_MAJOR', 'ABI_MINOR', 'ABI_WINDOW_BYTES', 'RETIRED_REGISTERS',
                     'RETIRED_CONTROL_BITS'):
            self.assertEqual(getattr(abi, name), getattr(npu, name), name)
        npu_caps = {m.name: m.value for m in npu.Capability}
        self.assertEqual({m.name: m.value for m in abi.Capability},
                         {**npu_caps, 'RISCV_SCALAR_CORE': 1 << 7})
        self.assertEqual(abi.REQUIRED_CAPABILITIES,
                         int(npu.REQUIRED_CAPABILITIES) | abi.Capability.RISCV_SCALAR_CORE)

    def test_prog_len_rounds_up_to_words(self) -> None:
        self.assertEqual([abi.prog_len_words(n) for n in (0, 1, 8, 9, 16)], [0, 1, 1, 2, 2])


class HeaderTests(unittest.TestCase):
    def test_checked_in_header_matches_the_generator(self) -> None:
        self.assertEqual(HEADER.read_text(encoding='utf-8'), render(),
                         'mmio.h is stale: run python src/export/backend/delegates/risc_v_npu/spec/gen_mmio_header.py')

    def test_generator_writes_into_its_device_folder(self) -> None:
        # The header belongs to the compile-time device, not to the vendor.
        self.assertEqual(HEADER, GENERATOR.parent / 'mmio.h')
        self.assertTrue(HEADER.is_file())
        self.assertFalse((ROOT / 'src/vendors/risc_v_npu/spec/gen_mmio_header.py').exists())

    def test_generator_check_runs_as_a_script(self) -> None:
        result = subprocess.run([sys.executable, str(GENERATOR), '--check'], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_header_values(self) -> None:
        text = HEADER.read_text(encoding='utf-8')
        defines = {n: int(v, 16) for n, v in re.findall(r'#define (RVNPU_\w+)\s+0x([0-9A-F]+)', text)}
        self.assertEqual(defines['RVNPU_MMIO_BASE'], 0x4000_0000)
        for reg in abi.MmioRegister:
            self.assertEqual(defines[f'RVNPU_MMIO_{reg.name}'], reg.value)
        self.assertEqual(defines['RVNPU_STATUS_ERROR_CODE_SHIFT'], 8)
        self.assertEqual(defines['RVNPU_ERR_MISALIGNED'], 0x12)

    def test_the_header_has_no_parameter_block(self) -> None:
        # Format 4 (issue #219): one kernel per GEMM shape, nothing read from DATA_BASE.
        self.assertNotIn('RVNPU_PARAM_', HEADER.read_text(encoding='utf-8'))


class DriverSourceTests(unittest.TestCase):
    def test_rv_npu_rt_registers_and_bits_match_the_spec(self) -> None:
        source = (DRIVER / 'pynq.cpp').read_text(encoding='utf-8')
        found = {name: int(value, 16) for name, value in re.findall(r'REG_(\w+) = (0x[0-9A-Fa-f]+)', source)}
        known = {m.name: m.value for m in abi.Register}
        isa = {m.name: m.value for m in abi.IsaRegister}
        self.assertTrue(found, 'no REG_* constants found in pynq.cpp')
        for name, value in found.items():
            with self.subTest(register=name):
                if name.startswith('ISA_'):
                    self.assertEqual(value, isa[name[4:]])
                else:
                    self.assertEqual(value, known.get(name, isa.get(name)))
        bits = {name: int(value) for name, value in re.findall(r'STATUS_(\w+) = (\d+)', source)}
        self.assertEqual(bits, {m.name: m.value for m in abi.IsaStatus})
        required = int(re.search(r'REQUIRED_CAPABILITIES = (0x[0-9A-Fa-f]+)u', source).group(1), 16)
        self.assertEqual(required | (1 << 7), abi.REQUIRED_CAPABILITIES)
        self.assertIn('CAP_RISCV_SCALAR_CORE = 1u << 7', source)
        self.assertEqual(int(re.search(r'kCva6DdrBytes = (0x[0-9A-Fa-f]+)', (DRIVER / 'load.cpp').read_text())
                             .group(1), 16), abi.DDR_BYTES)

    def test_rv_npu_rt_has_no_parameter_block(self) -> None:
        source = (DRIVER / 'rv_npu_rt.h').read_text(encoding='utf-8')
        self.assertNotIn('kParamBytes', source)
        self.assertNotRegex(source, r'\bPARAM_\w+ = \d+')

    def test_the_runtime_takes_the_register_map_from_the_spec(self) -> None:
        source = (ROOT / 'src/runtime/delegate/risc_v_npu.py').read_text(encoding='utf-8')
        self.assertIn('from src.vendors.risc_v_npu.spec.abi import', source)
        self.assertNotRegex(source, r'REG_\w+ = 0x')
        self.assertNotIn('src.vendors.npu_pynq', source)

    def test_no_sim_backend(self) -> None:
        from src.runtime.delegate import DelegateError, backend_class
        from src.runtime.delegate.risc_v_npu import RiscvNpuBackend
        self.assertIs(backend_class('risc_v_npu'), RiscvNpuBackend)
        self.assertEqual(backend_class('npu').__name__, 'NpuBackend')
        self.assertIsNone(backend_class('gpu'))
        with self.assertRaisesRegex(DelegateError, 'needs the board.*--backend host'):
            RiscvNpuBackend(Path('.'), None)


class LayoutCopyTests(unittest.TestCase):
    def test_layout_matches_npu_pynq(self) -> None:
        from src.vendors.npu_pynq.spec import layout as npu
        rng = np.random.default_rng(0)
        for m, n, k, tk in ((1, 1, 1, None), (33, 20, 320, None), (16, 48, 512, 128), (5, 17, 7, 4)):
            ours, theirs = layout.plan_gemm(m, n, k, tk=tk), npu.plan_gemm(m, n, k, tk=tk)
            self.assertEqual(vars(ours), vars(theirs))
            a = rng.integers(-128, 128, (m, k), dtype=np.int8)
            b = rng.integers(-128, 128, (k, n), dtype=np.int8)
            np.testing.assert_array_equal(layout.pack_a(ours, a), npu.pack_a(theirs, a))
            np.testing.assert_array_equal(layout.pack_b(ours, b), npu.pack_b(theirs, b))
            for name in ('a_bytes', 'b_bytes', 'c_bytes', 'b_panel', 'jobs'):
                self.assertEqual(getattr(ours, name), getattr(theirs, name))

    def test_data_layout_does_not_overlap(self) -> None:
        plan = layout.plan_gemm(33, 20, 320)
        d = layout.data_layout(plan)
        self.assertEqual(d.a_base, 0)   # no parameter block before A (issue #219)
        self.assertGreaterEqual(d.c_base, d.a_base + d.a_bytes)
        self.assertGreaterEqual(d.b_base, d.c_base + d.c_bytes)
        self.assertEqual((d.c_base % 64, d.b_base % 64), (0, 0))
        self.assertEqual(d.b_bytes, plan.b_bytes)   # the whole B: no segments (issue #219)
        self.assertEqual(d.b_bytes, plan.nt * plan.b_panel)
        self.assertFalse(hasattr(plan, 'segments'))
        for gone in ('PARAM_BYTES', 'PARAM_NAMES', 'PARAM_WORDS', 'param_block'):
            self.assertFalse(hasattr(layout, gone), gone)


class OverlayTests(unittest.TestCase):
    HWH = """<?xml version="1.0" encoding="UTF-8"?>
<SYSTEM>
  <MODULE INSTANCE="npu_accelerator_0">
    <PARAMETERS>
      <PARAMETER NAME="ROWS" VALUE="16"/>
      <PARAMETER NAME="COLUMNS" VALUE="16"/>
      <PARAMETER NAME="MAX_K" VALUE="256"/>
      <PARAMETER NAME="IN_BYTES" VALUE="8"/>
      <PARAMETER NAME="SCALAR_IMPL" VALUE="{impl}"/>
      <PARAMETER NAME="C_BASEADDR" VALUE="0x43C00000"/>
      <PARAMETER NAME="C_HIGHADDR" VALUE="0x43C0FFFF"/>
    </PARAMETERS>
  </MODULE>
  <PORT INSTANCE="npu_accelerator_0" PORT="m_axi_araddr"/>
  <PORT INSTANCE="npu_accelerator_0" PORT="m_axi_awaddr"/>
  <PORT INSTANCE="npu_accelerator_0" PORT="irq"/>
  <BUS SLAVEBUSINTERFACE="S_AXI_HP0"/>
  <CLOCK VALUE="100000000"/>
</SYSTEM>
"""

    def _artifacts(self, root: Path, impl: str = 'CVA6') -> Path:
        (root / 'npu_accelerator_cva6.bit').write_bytes(b'bit')
        (root / 'npu_accelerator_cva6.hwh').write_text(self.HWH.format(impl=impl), encoding='utf-8')
        return root

    def test_manifest_round_trip(self) -> None:
        from src.vendors.risc_v_npu.driver.overlay.build import write_manifest
        from src.vendors.risc_v_npu.driver.overlay.verify import verify_artifacts
        with tempfile.TemporaryDirectory() as tmp:
            root = self._artifacts(Path(tmp))
            manifest = write_manifest(root, source_commit='a' * 40, vivado_version='2025.1', array_size=16)
            self.assertEqual(manifest['scalar_impl'], 'CVA6')
            self.assertTrue(manifest['capabilities'] & (1 << 7))
            self.assertEqual(verify_artifacts(root)['capabilities'], manifest['capabilities'])

    def test_a_custom_build_is_refused(self) -> None:
        from src.vendors.risc_v_npu.driver.overlay.build import write_manifest
        from src.vendors.risc_v_npu.driver.overlay.verify import OverlayVerificationError, verify_artifacts
        with tempfile.TemporaryDirectory() as tmp:
            root = self._artifacts(Path(tmp), impl='CUSTOM')
            with self.assertRaisesRegex(OverlayVerificationError, 'SCALAR_IMPL'):
                write_manifest(root, source_commit='a' * 40, vivado_version='v', array_size=16)
            with self.assertRaisesRegex(OverlayVerificationError, 'bit 7'):
                write_manifest(root, source_commit='a' * 40, vivado_version='v', array_size=16,
                               capabilities=0x7B)
            root = self._artifacts(Path(tmp))
            write_manifest(root, source_commit='a' * 40, vivado_version='v', array_size=16)
            path = root / 'npu_accelerator_cva6.manifest.json'
            manifest = json.loads(path.read_text(encoding='utf-8'))
            manifest['capabilities'] = 0x7B
            path.write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertRaisesRegex(OverlayVerificationError, 'bit 7'):
                verify_artifacts(root)

    def test_verify_device_requires_bit_7(self) -> None:
        from src.vendors.risc_v_npu.driver.overlay.verify import OverlayVerificationError, verify_device
        regs = {0x00: abi.ABI_MAGIC, 0x04: 0x00020000, 0x08: 0xFB}
        self.assertEqual(verify_device(regs.__getitem__), 0xFB)
        regs[0x08] = 0x7B
        with self.assertRaisesRegex(OverlayVerificationError, 'bit 7'):
            verify_device(regs.__getitem__)


# ------------------------------------------------------- librv_npu_rt on a host

class _Buffer(ctypes.Structure):
    _fields_ = [('virt', ctypes.c_void_p), ('phys', ctypes.c_uint32), ('size', ctypes.c_uint32)]


class _Platform(ctypes.Structure):
    _fields_ = [('mmio', ctypes.c_void_p), ('io', _Buffer), ('code', _Buffer)]


def write_package(root: Path, plan: layout.GemmPlan, b: np.ndarray,
                  kernel: bytes, mem_bytes: int, b_from_input: bool = False) -> layout.DataLayout:
    """A one-delegate rv_programs.* package (format 4, or 5 with b_source 1 when
    ``b_from_input``) holding ``kernel``."""
    return write_tasks(root, [(plan, b, 0)], [(kernel, mem_bytes)], b_from_input)[0]


def write_tasks(root: Path, tasks, kernels, b_from_input: bool = False) -> list[layout.DataLayout]:
    """An rv_programs.* package (format 4): ``kernels`` as (image, mem_bytes),
    each image zero-padded to 8 bytes, and ``tasks`` as (plan, B, kernel index).
    ``b_from_input`` writes format 5 with b_source 1 on every task: B follows A
    in the input buffer and weights.bin is empty."""
    images = [image + bytes(-len(image) % 8) for image, _ in kernels]
    lines = [f'rv-programs {5 if b_from_input else 4} 16 16 256 {len(kernels)} {len(tasks)}']
    offset = 0
    for i, (image, (_, mem_bytes)) in enumerate(zip(images, kernels)):
        lines.append(f'kernel {i} {offset} {len(image)} {mem_bytes}')
        offset += len(image)
    layouts, weights = [], b''
    for i, (plan, b, kernel) in enumerate(tasks):
        data = layout.data_layout(plan)
        lines.append(f'task {i} {kernel} {plan.m} {plan.n} {plan.k} {plan.tm} {plan.tn} {plan.tk} '
                     f'{plan.a_bytes} {data.c_base} {plan.c_bytes} {data.b_base} {len(weights)} {plan.b_bytes}'
                     + (' 1' if b_from_input else ''))
        if not b_from_input:
            weights += layout.pack_b(plan, b).tobytes()
        layouts.append(data)
    (root / 'rv_programs.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (root / 'rv_programs.bin').write_bytes(b''.join(images))
    (root / 'weights.bin').write_bytes(weights)
    return layouts


def c_image(plan: layout.GemmPlan, planes: np.ndarray) -> np.ndarray:
    """``planes`` ([Kt, M, N] INT32) as the NPU writes them: one plane of C tiles per K chunk."""
    image = np.zeros(plan.c_bytes, np.uint8)
    for kc in range(plan.kt):
        for mi in range(plan.mt):
            for ni in range(plan.nt):
                rows, cols = plan.m_i(mi), plan.n_i(ni)
                tile = planes[kc, mi * plan.tm:mi * plan.tm + rows, ni * plan.tn:ni * plan.tn + cols]
                off = plan.c_offset(kc, mi, ni)
                image[off:off + 4 * rows * cols] = np.ascontiguousarray(tile).view(np.uint8).ravel()
    return image


def wrapping_sum(planes: np.ndarray) -> np.ndarray:
    """The K planes summed modulo 2^32, as libnpu_rt and librv_npu_rt sum them."""
    total = planes.astype(np.int64).sum(axis=0) & 0xFFFFFFFF
    return total.astype(np.uint32).view(np.int32)


@unittest.skipUnless(sys.platform.startswith('linux') and shutil.which('g++'), 'needs Linux and g++')
class DriverOnHostTests(unittest.TestCase):
    """librv_npu_rt against a fake CSR window that reports DONE at once: checks
    the overlay check, the SIM refusal, the format check, the code and data
    placement (one slot per kernel), the CSR writes and the C unpacking, which
    sums the K planes into the M x N output (nothing computes the GEMM)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        library = Path(cls.tmp.name) / 'librv_npu_rt.so'
        sources = [str(DRIVER / f) for f in ('load.cpp', 'execute.cpp', 'pynq.cpp', 'profile.cpp')]
        subprocess.run(['g++', '-std=c++17', '-O1', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC',
                        *sources, '-o', str(library)], check=True)
        lib = cls.lib = ctypes.CDLL(str(library))
        lib.rv_npu_rt_requirements.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32)]
        lib.rv_npu_rt_load.argtypes = [ctypes.c_char_p, ctypes.POINTER(_Platform)]
        lib.rv_npu_rt_error.restype = ctypes.c_char_p
        lib.rv_npu_rt_execute.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        lib.rv_npu_rt_stats.argtypes = [ctypes.POINTER(ctypes.c_int64)]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.lib.rv_npu_rt_close()
        cls.tmp.cleanup()

    def setUp(self) -> None:
        self.lib.rv_npu_rt_close()

    def _platform(self, root: Path, capabilities: int, check: bool = True):
        sizes = (ctypes.c_uint32 * 2)()
        if self.lib.rv_npu_rt_requirements(str(root).encode(), sizes) != 0:
            self.assertFalse(check, self.lib.rv_npu_rt_error())
            sizes[0], sizes[1] = 1 << 16, 1 << 12
        regs = np.zeros(64, np.uint32)
        regs[0x00 // 4], regs[0x04 // 4], regs[0x08 // 4] = abi.ABI_MAGIC, 0x00020000, capabilities
        regs[abi.IsaRegister.STATUS // 4] = abi.IsaStatus.DONE
        regs[abi.IsaRegister.CYCLES // 4], regs[abi.IsaRegister.JOBS // 4] = 100, 3
        io, code = np.zeros(sizes[0], np.uint8), np.zeros(sizes[1], np.uint8)
        platform = _Platform(regs.ctypes.data, _Buffer(io.ctypes.data, 0x1000_0000, sizes[0]),
                             _Buffer(code.ctypes.data, 0x1800_0000, sizes[1]))
        return platform, regs, io, code

    def test_sim_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = layout.plan_gemm(4, 4, 4)
            write_package(Path(tmp), plan, np.zeros((4, 4), np.int8), b'\x13\x00\x00\x00', 64)
            self.assertEqual(self.lib.rv_npu_rt_load(str(tmp).encode(), None), -1)
            self.assertIn(b'no SIM backend', self.lib.rv_npu_rt_error())

    def test_formats_1_to_3_are_refused(self) -> None:
        for old in (1, 2, 3):
            with self.subTest(format=old), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan = layout.plan_gemm(4, 4, 4)
                write_package(root, plan, np.zeros((4, 4), np.int8), b'\x13\x00\x00\x00', 64)
                table = root / 'rv_programs.txt'
                table.write_text(table.read_text().replace('rv-programs 4', f'rv-programs {old}'),
                                 encoding='utf-8')
                platform, *_ = self._platform(root, 0xFB, check=False)
                self.assertEqual(self.lib.rv_npu_rt_load(str(tmp).encode(), ctypes.byref(platform)), -1)
                self.assertIn(f'format {old}'.encode(), self.lib.rv_npu_rt_error())

    def test_an_inconsistent_table_is_refused(self) -> None:
        plan = layout.plan_gemm(20, 40, 300)
        data = layout.data_layout(plan)   # column tiles [0, 3), all staged
        for old, new, message in ((f' {data.b_base} 0 {plan.b_bytes}\n', f' {data.b_base} 0 {plan.b_panel}\n',
                                   b'bad B record'),
                                  # C over A's last bytes: c_base must be >= a_bytes (A at 0).
                                  (f' {plan.a_bytes} {data.c_base} ', f' {plan.a_bytes} {plan.a_bytes - 8} ',
                                   b'overlapping'),
                                  # A kernel image whose size is not a multiple of 8.
                                  ('kernel 0 0 8 64\n', 'kernel 0 0 6 64\n', b'kernel 0 has a bad record'),
                                  ('task 0 0 ', 'task 0 1 ', b'names no kernel')):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_package(root, plan, np.zeros((plan.k, plan.n), np.int8), b'\x13\x00\x00\x00', 64)
                table = root / 'rv_programs.txt'
                text = table.read_text()
                self.assertIn(old, text)
                table.write_text(text.replace(old, new), encoding='utf-8')
                platform, *_ = self._platform(root, 0xFB, check=False)
                self.assertEqual(self.lib.rv_npu_rt_load(str(tmp).encode(), ctypes.byref(platform)), -1)
                self.assertIn(message, self.lib.rv_npu_rt_error())

    def test_a_custom_overlay_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = layout.plan_gemm(4, 4, 4)
            write_package(Path(tmp), plan, np.zeros((4, 4), np.int8), b'\x13\x00\x00\x00', 64)
            platform, *_ = self._platform(Path(tmp), 0x7B)
            self.assertEqual(self.lib.rv_npu_rt_load(str(tmp).encode(), ctypes.byref(platform)), -1)
            self.assertIn(b'bit 7', self.lib.rv_npu_rt_error())

    def test_one_call(self) -> None:
        rng = np.random.default_rng(1)
        plan = layout.plan_gemm(20, 40, 300)   # 2 x 3 x 2 tiles
        a = rng.integers(-128, 128, (plan.m, plan.k), dtype=np.int8)
        b = rng.integers(-128, 128, (plan.k, plan.n), dtype=np.int8)
        kernel = bytes(range(1, 25))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = write_package(root, plan, b, kernel, 200)
            self.assertEqual(data.b_bytes, plan.b_bytes)   # io holds the whole B
            self.assertEqual(data.a_base, 0)
            sizes = (ctypes.c_uint32 * 2)()
            self.assertEqual(self.lib.rv_npu_rt_requirements(str(root).encode(), sizes), 0)
            self.assertEqual(list(sizes), [data.total_bytes, 256])   # one slot: mem_bytes rounded to 64
            platform, regs, io, code = self._platform(root, 0xFB)
            code[:] = 0xA5
            self.assertEqual(self.lib.rv_npu_rt_load(str(root).encode(), ctypes.byref(platform)), 0,
                             self.lib.rv_npu_rt_error())
            self.assertEqual(code[:24].tobytes(), kernel)        # the task's kernel, in slot 0
            self.assertFalse(code[24:256].any())                  # .bss and stack zeroed
            # K = 300 > MAX_K: two planes, summed into the M x N output.
            self.assertEqual(plan.kt, 2)
            planes = rng.integers(-2**31, 2**31, (plan.kt, plan.m, plan.n), dtype=np.int64).astype(np.int32)
            io[data.c_base:data.c_base + plan.c_bytes] = c_image(plan, planes)   # what the NPU would write
            # One guard row past M x N: the output is M x N, not Kt planes.
            out = np.full((plan.m + 1, plan.n), 0x5A5A5A5A, np.int32)
            buffers = (ctypes.c_void_p * 2)(a.ctypes.data, out.ctypes.data)
            self.assertEqual(self.lib.rv_npu_rt_execute(0, buffers, 2), 0)
            a0 = data.a_base
            np.testing.assert_array_equal(io[a0:a0 + plan.a_bytes], layout.pack_a(plan, a).view(np.uint8))
            staged = layout.pack_b(plan, b).view(np.uint8)   # the whole B, staged once
            np.testing.assert_array_equal(io[data.b_base:data.b_base + staged.size], staged)
            np.testing.assert_array_equal(out[:plan.m], wrapping_sum(planes))
            self.assertTrue((out[plan.m] == 0x5A5A5A5A).all())
            self.assertEqual(regs[abi.IsaRegister.PROG_ADDR // 4], 0x1800_0000)   # the kernel, every run
            self.assertEqual(regs[abi.IsaRegister.PROG_LEN // 4], abi.prog_len_words(len(kernel)))
            self.assertEqual(regs[abi.IsaRegister.DATA_BASE // 4], 0x1000_0000)
            self.assertEqual(regs[abi.IsaRegister.CONTROL // 4], 1)
            stats = (ctypes.c_int64 * 7)()
            self.lib.rv_npu_rt_stats(stats)
            self.assertEqual(list(stats)[:3], [1, 3, 100])   # calls, jobs, cycles: one kernel run

    def test_b_from_the_input_is_packed_into_the_b_window(self) -> None:
        # Format 5, b_source 1: no weights.bin; the whole B is packed from the
        # input buffer (A, then B) into the window at b_base, at every call.
        rng = np.random.default_rng(3)
        plan = layout.plan_gemm(16, 40, 300)   # 1 x 3 x 2 tiles
        a = rng.integers(-128, 128, (plan.m, plan.k), dtype=np.int8)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = write_package(root, plan, None, b'\x13\x00\x00\x00', 64, b_from_input=True)
            self.assertEqual((root / 'weights.bin').stat().st_size, 0)
            platform, regs, io, code = self._platform(root, 0xFB)
            self.assertEqual(self.lib.rv_npu_rt_load(str(root).encode(), ctypes.byref(platform)), 0,
                             self.lib.rv_npu_rt_error())
            for seed in (4, 5):
                b = np.random.default_rng(seed).integers(-128, 128, (plan.k, plan.n), dtype=np.int8)
                io[data.b_base:] = 0xEE              # stale bytes: the padding must be zeroed
                packed = np.concatenate([a.ravel(), b.ravel()])
                out = np.zeros((plan.m, plan.n), np.int32)
                buffers = (ctypes.c_void_p * 2)(packed.ctypes.data, out.ctypes.data)
                self.assertEqual(self.lib.rv_npu_rt_execute(0, buffers, 2), 0, self.lib.rv_npu_rt_error())
                a0 = data.a_base
                np.testing.assert_array_equal(io[a0:a0 + plan.a_bytes], layout.pack_a(plan, a).view(np.uint8))
                staged = layout.pack_b(plan, b).view(np.uint8)
                np.testing.assert_array_equal(io[data.b_base:data.b_base + staged.size], staged)

    def test_each_task_runs_its_own_kernel(self) -> None:
        # Two shapes, three tasks: tasks 0 and 2 share kernel 0, task 1 has kernel 1.
        small, large = layout.plan_gemm(4, 4, 8), layout.plan_gemm(20, 40, 300)
        zeros = lambda plan: np.zeros((plan.k, plan.n), np.int8)
        k0, k1 = bytes(range(1, 17)), bytes(range(101, 109))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            layouts = write_tasks(root, [(small, zeros(small), 0), (large, zeros(large), 1),
                                         (small, zeros(small), 0)], [(k0, 100), (k1, 64)])
            sizes = (ctypes.c_uint32 * 2)()
            self.assertEqual(self.lib.rv_npu_rt_requirements(str(root).encode(), sizes), 0)
            # io: the largest task's data block; code: one slot per kernel (128 + 64).
            self.assertEqual(list(sizes), [max(d.total_bytes for d in layouts), 192])
            platform, regs, io, code = self._platform(root, 0xFB)
            self.assertEqual(self.lib.rv_npu_rt_load(str(root).encode(), ctypes.byref(platform)), 0,
                             self.lib.rv_npu_rt_error())
            self.assertEqual(code[:16].tobytes(), k0)
            self.assertEqual(code[128:136].tobytes(), k1)
            for task, (plan, slot, image) in enumerate(((small, 0, k0), (large, 128, k1), (small, 0, k0))):
                with self.subTest(task=task):
                    a = np.zeros((plan.m, plan.k), np.int8)
                    out = np.zeros((plan.m, plan.n), np.int32)
                    buffers = (ctypes.c_void_p * 2)(a.ctypes.data, out.ctypes.data)
                    self.assertEqual(self.lib.rv_npu_rt_execute(task, buffers, 2), 0, self.lib.rv_npu_rt_error())
                    self.assertEqual(regs[abi.IsaRegister.PROG_ADDR // 4], 0x1800_0000 + slot)
                    self.assertEqual(regs[abi.IsaRegister.PROG_LEN // 4], abi.prog_len_words(len(image)))

    def test_the_k_planes_are_summed_with_wraparound(self) -> None:
        plan = layout.plan_gemm(5, 7, 600)     # one row and column tile, three K chunks
        self.assertEqual((plan.mt, plan.nt, plan.kt), (1, 1, 3))
        planes = np.random.default_rng(2).integers(-1000, 1000, (plan.kt, plan.m, plan.n)).astype(np.int32)
        int_max, int_min = np.iinfo(np.int32).max, np.iinfo(np.int32).min
        planes[:, 0, 0] = (int_max, 1, 0)            # wraps to INT32_MIN
        planes[:, 0, 1] = (int_min, -1, 0)           # wraps to INT32_MAX
        planes[:, 0, 2] = (int_max, int_max, 2)      # wraps to 0
        planes[:, 1, 0] = (int_max, 1, -1)           # wraps there and back
        expected = wrapping_sum(planes)
        self.assertEqual(expected[0, :3].tolist(), [int_min, int_max, 0])
        self.assertEqual(expected[1, 0], int_max)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = write_package(root, plan, np.zeros((plan.k, plan.n), np.int8),
                                 b'\x13\x00\x00\x00', 64)
            platform, regs, io, code = self._platform(root, 0xFB)
            self.assertEqual(self.lib.rv_npu_rt_load(str(root).encode(), ctypes.byref(platform)), 0,
                             self.lib.rv_npu_rt_error())
            io[data.c_base:data.c_base + plan.c_bytes] = c_image(plan, planes)
            a = np.zeros((plan.m, plan.k), np.int8)
            out = np.full((plan.m + 1, plan.n), 0x5A5A5A5A, np.int32)
            buffers = (ctypes.c_void_p * 2)(a.ctypes.data, out.ctypes.data)
            for _ in range(2):   # a second call overwrites the output, it does not accumulate
                self.assertEqual(self.lib.rv_npu_rt_execute(0, buffers, 2), 0, self.lib.rv_npu_rt_error())
                np.testing.assert_array_equal(out[:plan.m], expected)
            self.assertTrue((out[plan.m] == 0x5A5A5A5A).all())

    def test_an_error_code_is_returned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = layout.plan_gemm(4, 4, 4)
            write_package(Path(tmp), plan, np.zeros((4, 4), np.int8), b'\x13\x00\x00\x00', 64)
            platform, regs, *_ = self._platform(Path(tmp), 0xFB)
            self.assertEqual(self.lib.rv_npu_rt_load(str(tmp).encode(), ctypes.byref(platform)), 0)
            regs[abi.IsaRegister.STATUS // 4] = abi.IsaStatus.DONE | abi.IsaStatus.ERROR
            regs[abi.IsaRegister.ERROR // 4] = abi.MmioError.MISALIGNED
            a, out = np.zeros((4, 4), np.int8), np.zeros((4, 4), np.int32)
            buffers = (ctypes.c_void_p * 2)(a.ctypes.data, out.ctypes.data)
            self.assertEqual(self.lib.rv_npu_rt_execute(0, buffers, 2), 0x12)


if __name__ == '__main__':
    unittest.main()
