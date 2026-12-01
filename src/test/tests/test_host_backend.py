"""delegate/host.py: a package's delegates run as INT8 GEMMs on this CPU.

Each case writes the two files the host backend reads, a device's program
table and weights.bin holding every program's B as pack_b lays it out, then
calls the backend through its C entry point, as __delegate__ would, and
compares the result with numpy's A @ B.
"""

import ctypes
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.runtime.delegate import DelegateError
from src.runtime.delegate.host import HostBackend, read_programs, unpack_b
from src.vendors.npu_pynq.spec.layout import GemmPlan, pack_b

# (m, n, k, tm, tn, tk): partial row, column and K tiles, a single tile, several K chunks.
SHAPES = [(3, 40, 300, 16, 16, 256), (1, 16, 16, 1, 16, 256), (16, 33, 600, 16, 16, 256)]


#: The table each device's back end writes, without its counts; neither has
#: segments (issue #219).
TABLES = {'npu': ('programs.txt', 'npu-programs 2 16 16 256 0'),
          'risc_v_npu': ('rv_programs.txt', 'rv-programs 4 16 16 256')}


def write_package(root: Path, device: str, shapes) -> list[np.ndarray]:
    """Program table and weights.bin for ``shapes``; returns each program's B.

    Each task line carries the task's whole B; the fields the host backend
    does not read (data block, ISA words, kernel images) are zero. risc_v_npu
    (rv-programs 4) gets one kernel line per distinct shape.
    """
    rng = np.random.default_rng(0)
    blobs, lines, bs, offset, kernels = [], [], [], 0, {}
    for index, shape in enumerate(shapes):
        plan = GemmPlan(*shape)
        b = rng.integers(-128, 128, (plan.k, plan.n), dtype=np.int8)
        packed = pack_b(plan, b)
        bs.append(b)
        blobs.append(packed)
        shape_words = ' '.join(str(v) for v in shape)
        if device == 'npu':
            # task <id> <m> <n> <k> <tm> <tn> <tk> <a_bytes> <c_base> <c_bytes>
            #      <word_offset> <length> <weight_offset> <b_bytes> <nrel> <rel>...
            lines.append(f'task {index} {shape_words} 0 0 0 0 0 {offset} {packed.size} 1 0')
        else:
            # task <id> <kernel> <m> <n> <k> <tm> <tn> <tk> <a_bytes> <c_base> <c_bytes>
            #      <b_base> <weight_offset> <b_bytes>
            kernel = kernels.setdefault(shape, len(kernels))
            lines.append(f'task {index} {kernel} {shape_words} 0 0 0 0 {offset} {packed.size}')
        offset += packed.size
    table, header = TABLES[device]
    if device == 'npu':
        head = [f'{header} {len(shapes)}']
    else:
        # kernel <index> <offset> <bin_bytes> <mem_bytes>
        head = [f'{header} {len(kernels)} {len(shapes)}',
                *(f'kernel {i} {64 * i} 64 128' for i in range(len(kernels)))]
    (root / table).write_text('\n'.join([*head, *lines]) + '\n')
    (root / 'weights.bin').write_bytes(np.concatenate(blobs).tobytes())
    return bs


def first_task(text: str) -> int:
    """The index of the first task line in a program table."""
    return next(i for i, line in enumerate(text.split('\n')) if line.startswith('task '))


def call(backend: HostBackend, index: int, a: np.ndarray, n: int) -> tuple[int, np.ndarray]:
    a = np.ascontiguousarray(a, np.int8)
    out = np.zeros((a.shape[0], n), np.int32)
    buffers = (ctypes.c_void_p * 2)(a.ctypes.data, out.ctypes.data)
    fn = ctypes.cast(backend.execute, type(backend._fn))
    return fn(index, buffers, 2), out


class HostBackendTests(unittest.TestCase):
    def check(self, device: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bs = write_package(root, device, SHAPES)
            backend = HostBackend(root, device)
            rng = np.random.default_rng(1)
            for index, (shape, b) in enumerate(zip(SHAPES, bs)):
                m, n, k = shape[:3]
                a = rng.integers(-128, 128, (m, k), dtype=np.int8)
                rc, out = call(backend, index, a, n)
                self.assertEqual(rc, 0, backend.message)
                np.testing.assert_array_equal(out, a.astype(np.int32) @ b.astype(np.int32))
            stats = backend.stats()
            self.assertEqual(stats['calls'], len(SHAPES))
            self.assertEqual(stats['jobs'], 0)
            self.assertEqual(stats['macs'], sum(m * n * k for m, n, k, *_ in SHAPES))
            backend.close()

    def test_npu_package(self):
        self.check('npu')

    def test_risc_v_npu_package(self):
        self.check('risc_v_npu')

    def test_old_formats_are_refused(self):
        # npu-programs 1 and rv-programs 2 split B into seg lines; rv-programs 3
        # had one kernel and a parameter block (issue #219 removed them all).
        for device, old in (('npu', 'npu-programs 1'), ('risc_v_npu', 'rv-programs 2'),
                            ('risc_v_npu', 'rv-programs 3')):
            with self.subTest(device=device, old=old), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_package(root, device, SHAPES[:1])
                table_name, header = TABLES[device]
                table = root / table_name
                table.write_text(table.read_text().replace(' '.join(header.split()[:2]), old))
                with self.assertRaisesRegex(DelegateError, f'expected format {" ".join(header.split()[:2])}'):
                    read_programs(root, device)

    def test_seg_lines_and_short_task_lines_are_refused(self):
        for device in ('npu', 'risc_v_npu'):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_package(root, device, SHAPES[:1])
                table = root / TABLES[device][0]
                text = table.read_text()
                table.write_text(text + 'seg 0 3 0 4096\n')
                with self.assertRaisesRegex(DelegateError, 'unexpected line'):
                    read_programs(root, device)
                lines = text.split('\n')
                task = first_task(text)
                lines[task] = ' '.join(lines[task].split()[:-1])   # one word short
                table.write_text('\n'.join(lines))
                with self.assertRaisesRegex(DelegateError, 'bad task line'):
                    read_programs(root, device)

    def test_risc_v_npu_kernels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Two tasks of one shape share a kernel.
            write_package(root, 'risc_v_npu', [SHAPES[0], SHAPES[1], SHAPES[0]])
            table = root / 'rv_programs.txt'
            text = table.read_text()
            self.assertTrue(text.startswith('rv-programs 4 16 16 256 2 3\n'))
            self.assertIn('task 2 0 ', text)
            self.assertEqual(len(read_programs(root, 'risc_v_npu')), 3)
            # A task naming a kernel that is not listed.
            table.write_text(text.replace('task 2 0 ', 'task 2 2 '))
            with self.assertRaisesRegex(DelegateError, 'names no kernel'):
                read_programs(root, 'risc_v_npu')
            # Kernel lines out of order.
            table.write_text(text.replace('kernel 1 ', 'kernel 5 '))
            with self.assertRaisesRegex(DelegateError, 'bad kernel line'):
                read_programs(root, 'risc_v_npu')

    def test_b_from_the_input(self):
        # b_source 1 (npu-programs 3, rv-programs 5): B follows A in the input
        # buffer and weights.bin holds nothing for it.
        shape = (16, 256, 64, 16, 16, 64)
        plan = GemmPlan(*shape)
        words = ' '.join(map(str, shape))
        for device, lines in (('npu', ['npu-programs 3 16 16 256 0 1',
                                       f'task 0 {words} 0 0 0 0 0 0 {plan.b_bytes} 1 0']),
                              ('risc_v_npu', ['rv-programs 5 16 16 256 1 1', 'kernel 0 0 64 128',
                                              f'task 0 0 {words} 0 0 0 0 0 {plan.b_bytes} 1'])):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / TABLES[device][0]).write_text('\n'.join(lines) + '\n')
                self.assertEqual([source for *_, source in read_programs(root, device)], [1])
                (root / 'weights.bin').write_bytes(b'')
                backend = HostBackend(root, device)
                rng = np.random.default_rng(4)
                for _ in range(2):
                    a = rng.integers(-128, 128, (plan.m, plan.k), dtype=np.int8)
                    b = rng.integers(-128, 128, (plan.k, plan.n), dtype=np.int8)
                    packed = np.concatenate([a.ravel(), b.ravel()])
                    out = np.zeros((plan.m, plan.n), np.int32)
                    buffers = (ctypes.c_void_p * 2)(packed.ctypes.data, out.ctypes.data)
                    fn = ctypes.cast(backend.execute, type(backend._fn))
                    self.assertEqual(fn(0, buffers, 2), 0, backend.message)
                    np.testing.assert_array_equal(out, a.astype(np.int32) @ b.astype(np.int32))
                backend.close()

    def test_unpack_inverts_pack_b(self):
        plan = GemmPlan(5, 37, 513, 16, 16, 256)
        b = np.random.default_rng(2).integers(-128, 128, (plan.k, plan.n), dtype=np.int8)
        np.testing.assert_array_equal(unpack_b(plan, pack_b(plan, b)), b)

    def test_a_bad_index_reports_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_package(root, 'npu', SHAPES[:1])
            backend = HostBackend(root, 'npu')
            rc, _ = call(backend, 0, np.zeros((3, 300), np.int8), 40)
            self.assertEqual(rc, 0)
            buffers = (ctypes.c_void_p * 2)()
            fn = ctypes.cast(backend.execute, type(backend._fn))
            self.assertEqual(fn(5, buffers, 2), 1)
            self.assertEqual(backend.stats()['error_program'], 5)
            self.assertIn('IndexError', backend.message)
            backend.close()

    def test_unknown_device_and_missing_table_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(DelegateError):
                read_programs(Path(tmp), 'gpu')
            with self.assertRaises(DelegateError):
                read_programs(Path(tmp), 'npu')


if __name__ == '__main__':
    unittest.main()
