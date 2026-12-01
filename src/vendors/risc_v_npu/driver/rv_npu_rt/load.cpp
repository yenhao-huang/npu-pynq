/* Load a package: the program table, the GEMM kernels, and the weights.
 *
 * rv_programs.txt (written by the back end's risc_v_npu delegate), format 5:
 *   rv-programs 5 <rows> <columns> <max_k> <kernel_count> <task_count>
 *   kernel <index> <offset> <bin_bytes> <mem_bytes>            (index 0, 1, ...)
 *   task <id> <kernel> <m> <n> <k> <tm> <tn> <tk> <a_bytes> <c_base> <c_bytes>
 *        <b_base> <weight_offset> <b_bytes> <b_source>        (one line; id 0, 1, ...)
 * b_source is 0 (B in weights.bin) or 1 (B in the input buffer after A,
 * packed by execute.cpp at every call). Format 4 is the same without
 * b_source (every B in weights.bin) and is still read.
 *
 * rv_programs.bin holds the package's RV32IMC kernels, one per GEMM shape,
 * back to back: kernel i is <bin_bytes> (a multiple of 8) at <offset>.
 * <mem_bytes> (>= <bin_bytes>) is what it uses from its load address while it
 * runs: the image plus .bss and the stack that crt0 places after it. Each
 * kernel gets its own slot of mem_bytes rounded up to 64 in the code buffer,
 * slots in index order, filled once here; .data is not reloaded between runs.
 * Formats 1 to 3 (segments, or one kernel and a parameter block) are not
 * read any more.
 *
 * The data block at DATA_BASE (the io buffer) is laid out as
 * src/vendors/risc_v_npu/spec/layout.py DataLayout says: A tiles at 0, C
 * planes at <c_base> (<c_bytes>: every K plane, which reduceOutput sums into
 * the M x N output), the task's whole B (<b_bytes> from <weight_offset> in
 * weights.bin) at <b_base>. Nothing is relocated: each kernel has its task's
 * offsets built in and adds them to DATA_BASE itself.
 */
#include "rv_npu_rt.h"

#include <algorithm>
#include <cstring>
#include <fstream>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rv_npu_rt {

State rt;

namespace {

/* CVA6 reaches DDR at 0x0000_0000 - 0x1FFF_FFFF only (spec/abi.py DDR_BYTES). */
constexpr uint64_t kCva6DdrBytes = 0x20000000ull;
constexpr uint32_t kSlotAlign = 64;

uint32_t alignUp(uint32_t v, uint32_t to) { return (v + to - 1) / to * to; }

bool parse(const std::string &dir, std::vector<Program> &programs,
           std::vector<Kernel> &kernels, int32_t limits[3], std::string &error) {
  std::ifstream in(dir + "/rv_programs.txt");
  if (!in) {
    error = "cannot read " + dir + "/rv_programs.txt";
    return false;
  }
  std::string tag;
  int version = 0, kernelCount = 0, count = 0;
  in >> tag >> version;
  if (!in || tag != "rv-programs") {
    error = "rv_programs.txt: unknown format";
    return false;
  }
  if (version != 4 && version != 5) {
    error = "rv_programs.txt: format " + std::to_string(version) +
            " is not supported (this librv_npu_rt reads formats 4 and 5: one kernel per GEMM shape, "
            "no parameter block, the whole B per task); export the model again";
    return false;
  }
  in >> limits[0] >> limits[1] >> limits[2] >> kernelCount >> count;
  if (!in || kernelCount < 0 || count < 0 || (count > 0 && kernelCount == 0)) {
    error = "rv_programs.txt: bad header";
    return false;
  }
  kernels.assign(kernelCount, Kernel{});
  uint32_t next = 0, slot = 0;
  for (int i = 0; i < kernelCount; ++i) {
    int index = 0;
    Kernel &k = kernels[i];
    in >> tag >> index >> k.offset >> k.binBytes >> k.memBytes;
    if (!in || tag != "kernel" || index != i) {
      error = "rv_programs.txt: kernels out of order";
      return false;
    }
    if (k.offset != next || k.binBytes == 0 || k.binBytes % 8 || k.memBytes < k.binBytes) {
      error = "rv_programs.txt: kernel " + std::to_string(i) + " has a bad record";
      return false;
    }
    next += k.binBytes;
    k.slot = slot;
    slot += alignUp(k.memBytes, kSlotAlign);
  }
  programs.assign(count, Program{});
  for (int i = 0; i < count; ++i) {
    int id = 0;
    Program &p = programs[i];
    in >> tag >> id >> p.kernel >> p.m >> p.n >> p.k >> p.tm >> p.tn >> p.tk >> p.aBytes >>
        p.cBase >> p.cBytes >> p.bBase >> p.weightOffset >> p.bBytes;
    if (version >= 5)
      in >> p.bSource;
    if (!in || tag != "task" || id != i) {
      error = "rv_programs.txt: tasks out of order";
      return false;
    }
    if (p.kernel < 0 || p.kernel >= kernelCount) {
      error = "rv_programs.txt: task " + std::to_string(i) + " names no kernel";
      return false;
    }
    if (std::min({p.m, p.n, p.k, p.tm, p.tn, p.tk}) < 1 || p.tm > p.m || p.tn > p.n ||
        p.tk > p.k) {
      error = "rv_programs.txt: task " + std::to_string(i) + " has a bad shape";
      return false;
    }
    if (static_cast<int64_t>(p.cBase) < static_cast<int64_t>(p.aBytes) ||
        static_cast<int64_t>(p.bBase) < static_cast<int64_t>(p.cBase) + p.cBytes) {
      error = "rv_programs.txt: task " + std::to_string(i) + " has an overlapping data layout";
      return false;
    }
    if (p.weightOffset < 0 || (p.bSource != B_WEIGHTS && p.bSource != B_INPUT) ||
        static_cast<int64_t>(p.bBytes) != static_cast<int64_t>(ceilDiv(p.n, p.tn)) * bPanel(p)) {
      error = "rv_programs.txt: task " + std::to_string(i) + " has a bad B record";
      return false;
    }
  }
  return true;
}

void sizes(const std::vector<Program> &programs, const std::vector<Kernel> &kernels,
           uint32_t out[2]) {
  uint32_t io = 8, code = 8;
  for (const Program &p : programs) {
    io = std::max<uint32_t>(io, p.aBytes);
    io = std::max<uint32_t>(io, p.cBase + p.cBytes);
    io = std::max<uint32_t>(io, p.bBase + p.bBytes);
  }
  for (const Kernel &k : kernels)
    code = std::max<uint32_t>(code, k.slot + alignUp(k.memBytes, kSlotAlign));
  out[0] = io;
  out[1] = code;
}

bool inWindow(const rv_npu_rt_buffer &b) {
  return static_cast<uint64_t>(b.phys) + b.size <= kCva6DdrBytes;
}

} // namespace

bool readTable(const std::string &dir, std::vector<Program> &programs,
               std::vector<Kernel> &kernels, int32_t limits[3], std::string &error) {
  return parse(dir, programs, kernels, limits, error);
}

} // namespace rv_npu_rt

using namespace rv_npu_rt;

extern "C" int rv_npu_rt_requirements(const char *package_dir, uint32_t out[2]) {
  std::vector<Program> programs;
  std::vector<Kernel> kernels;
  int32_t limits[3];
  if (!readTable(package_dir, programs, kernels, limits, rt.message))
    return -1;
  sizes(programs, kernels, out);
  return 0;
}

extern "C" int rv_npu_rt_load(const char *package_dir, const rv_npu_rt_platform *platform) {
  rv_npu_rt_close();
  if (!platform) {
    rt.message = "risc_v_npu has no SIM backend: npu_pynq's SIM is an ISA model and cannot "
                 "run RISC-V";
    return -1;
  }
  std::string dir = package_dir;
  int32_t limits[3];
  if (!parse(dir, rt.programs, rt.kernels, limits, rt.message))
    return -1;
  uint32_t need[2];
  sizes(rt.programs, rt.kernels, need);

  if (!checkOverlay(platform->mmio, rt.message))
    return -1;
  rt.mmio = platform->mmio;
  rt.io = platform->io;
  rt.code = platform->code;
  if (rt.io.size < need[0] || rt.code.size < need[1]) {
    rt.message = "platform buffers are smaller than rv_npu_rt_requirements (io " +
                 std::to_string(rt.io.size) + " < " + std::to_string(need[0]) + " or code " +
                 std::to_string(rt.code.size) + " < " + std::to_string(need[1]) + " bytes)";
    return -1;
  }
  if (!inWindow(rt.io) || !inWindow(rt.code)) {
    rt.message = "platform buffers lie outside CVA6's DDR window (0x00000000-0x1FFFFFFF)";
    return -1;
  }
  if ((rt.io.phys | rt.code.phys) % 8) {
    rt.message = "platform buffers must be 8-byte aligned";
    return -1;
  }

  /* Each kernel into its slot; the rest of the slot (.bss, stack) zeroed. */
  uint32_t binTotal = rt.kernels.empty() ? 0 : rt.kernels.back().offset + rt.kernels.back().binBytes;
  std::ifstream bin(dir + "/rv_programs.bin", std::ios::binary);
  std::vector<char> images(binTotal);
  if (!bin.read(images.data(), static_cast<std::streamsize>(binTotal))) {
    rt.message = "cannot read rv_programs.bin";
    return -1;
  }
  uint8_t *code = static_cast<uint8_t *>(rt.code.virt);
  std::memset(code, 0, need[1]);
  for (const Kernel &k : rt.kernels)
    std::memcpy(code + k.slot, images.data() + k.offset, k.binBytes);

  /* weights.bin, mapped read-only; pages load on demand. */
  std::string path = dir + "/weights.bin";
  int fd = open(path.c_str(), O_RDONLY);
  struct stat st {};
  if (fd < 0 || fstat(fd, &st) != 0) {
    if (fd >= 0)
      close(fd);
    rt.message = "cannot open " + path;
    return -1;
  }
  rt.weightBytes = static_cast<size_t>(st.st_size);
  void *mapped = rt.weightBytes ? mmap(nullptr, rt.weightBytes, PROT_READ, MAP_SHARED, fd, 0) : nullptr;
  close(fd);
  if (mapped == MAP_FAILED) {
    rt.weightBytes = 0;
    rt.message = "cannot map " + path;
    return -1;
  }
  rt.weights = static_cast<const uint8_t *>(mapped);
  for (const Program &p : rt.programs)
    if (p.bSource == B_WEIGHTS &&
        static_cast<uint64_t>(p.weightOffset) + static_cast<uint64_t>(p.bBytes) > rt.weightBytes) {
      rt.message = "rv_programs.txt: a task's weights lie outside weights.bin";
      return -1;
    }
  return 0;
}

extern "C" void rv_npu_rt_close(void) {
  if (rt.weights)
    munmap(const_cast<uint8_t *>(rt.weights), rt.weightBytes);
  int64_t timeout = rt.timeoutNs;
  rt = State{};
  rt.timeoutNs = timeout;
}

extern "C" void rv_npu_rt_set_timeout_ms(int64_t ms) { rt.timeoutNs = ms > 0 ? ms * 1000000 : 0; }

extern "C" void rv_npu_rt_stats(int64_t out[7]) {
  out[0] = rt.calls;
  out[1] = rt.jobs;
  out[2] = rt.cycles;
  out[3] = rt.macs;
  out[4] = rt.polls;
  out[5] = rt.error;
  out[6] = rt.errorProgram;
}

extern "C" const char *rv_npu_rt_error(void) { return rt.message.c_str(); }
