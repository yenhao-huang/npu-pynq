/* librv_npu_rt: the risc_v_npu delegate backend (the CVA6 scalar core).
 *
 * The runtime's __delegate__ dispatcher calls rv_npu_rt_execute(index, buffers)
 * for every delegate id that belongs to risc_v_npu. The library packs the INT8
 * input into A tiles, stages the program's whole B, starts the program's
 * RISC-V kernel on CVA6 once and waits for it; then
 * it unpacks the INT32 partial planes (one per K chunk) into the output,
 * summing them: the output is the M x N product, the delegated subgraph's
 * result, as libnpu_rt's.
 *
 * Modelled on src/vendors/npu_pynq/driver/npu_rt (libnpu_rt); the C interface
 * keeps its shape with the prefix rv_npu_rt_. Differences:
 *
 *   - the package holds flat position-independent RV32IMC kernels, one per
 *     GEMM shape (issue #219), not ISA words, and they are never patched:
 *     each has its program's tiling and data-block offsets built in and adds
 *     them to DATA_BASE, so the staged B sits inside the data block (io) at
 *     the program's b_base instead of in a separate stage buffer. The
 *     platform therefore has two buffers, io and code, not three; every
 *     kernel gets its own slot in code, filled once at load;
 *   - no segments and no parameter block (issue #219): every program stages
 *     its whole B and runs its kernel once, so io holds the largest
 *     program's A, C and B together;
 *   - PYNQ only. There is no SIM backend: npu_pynq's SIM is a model of the
 *     64-bit ISA and cannot run RISC-V. rv_npu_rt_load(dir, NULL) fails.
 *   - rv_npu_rt_load checks that the overlay reports the CVA6 scalar core
 *     (capability bit 7, RISCV_SCALAR_CORE in spec/abi.py).
 *
 * The package format (rv_programs.bin / rv_programs.txt, format 5) is described in
 * src/vendors/risc_v_npu/README.md and in load.cpp.
 */
#ifndef RV_NPU_RT_H
#define RV_NPU_RT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  void *virt;      /* CPU address */
  uint32_t phys;   /* what the NPU and CVA6 see */
  uint32_t size;
} rv_npu_rt_buffer;

typedef struct {
  volatile uint32_t *mmio;  /* the accelerator's CSR window (AXI-Lite) */
  rv_npu_rt_buffer io;      /* A tiles, C planes, staged B (uncached) */
  rv_npu_rt_buffer code;    /* the RISC-V kernels, each with room for its .bss and stack */
} rv_npu_rt_platform;

/* Bytes the package needs in io and code. 0 on success. */
int rv_npu_rt_requirements(const char *package_dir, uint32_t sizes[2]);

/* Read rv_programs.txt / rv_programs.bin, map weights.bin, check the overlay,
 * copy the kernels into code. platform == NULL is refused (no SIM backend).
 * 0 on success; see rv_npu_rt_error(). */
int rv_npu_rt_load(const char *package_dir, const rv_npu_rt_platform *platform);

/* Run program `index`: buffers[0] the INT8 M x K input (for a program whose B
 * comes from the input, b_source 1, the INT8 K x N B follows right after it),
 * buffers[1] the INT32
 * M x N output (the K planes summed, wrapping modulo 2^32). 0 on success, else the ISA_ERROR code (a DONE code, an MMIO
 * fault or a matrix-core fault), 0xfd on a timeout, 0xfe on a bad call, 0xff
 * when the run ended without DONE or ERROR. */
int rv_npu_rt_execute(int64_t index, void **buffers, int count);

/* Give up on a run after this many milliseconds (default 10000; 0 waits
 * forever). The hardware has no timeout of its own: a program that never
 * writes DONE keeps CVA6 running until reset. */
void rv_npu_rt_set_timeout_ms(int64_t ms);

/* calls, jobs, cycles, macs, polls, error, error_program */
void rv_npu_rt_stats(int64_t out[7]);

/* Phase profiling, as npu_rt_profile. */
void rv_npu_rt_profile(int enable, int64_t event_capacity);
int64_t rv_npu_rt_program_count(void);

/* Per program `index`, RV_NPU_RT_PHASE_FIELDS values, in order (as npu_rt):
 *   m, n, k, calls, call_ns_min, call_ns_max,
 *   prepare_activation_ns, prepare_weights_ns, npu_run_ns, reduce_output_ns,
 *   npu_run_cycles, polls, jobs,
 *   prepare_activation_bytes, prepare_weights_bytes, reduce_output_bytes */
#define RV_NPU_RT_PHASE_FIELDS 16
int rv_npu_rt_phase_stats(int64_t index, int64_t out[RV_NPU_RT_PHASE_FIELDS]);

/* Timeline events: program index, phase (0 prepare_activation,
 * 1 prepare_weights, 2 npu_run, 3 reduce_output), begin_ns, end_ns. As
 * npu_rt_events. */
#define RV_NPU_RT_EVENT_FIELDS 4
int64_t rv_npu_rt_events(int64_t *out, int64_t max, int64_t *dropped);
const char *rv_npu_rt_error(void);
void rv_npu_rt_close(void);

#ifdef __cplusplus
}

#include <string>
#include <vector>

namespace rv_npu_rt {

/* Where a program's B comes from (rv_programs.txt b_source): weights.bin at
 * weight_offset, or the input buffer after A, packed by execute.cpp at every
 * call into the same tile layout (weight_offset is then 0). */
enum BSource : int32_t { B_WEIGHTS = 0, B_INPUT = 1 };

struct Program {
  int32_t kernel;          /* index into State::kernels */
  int32_t bSource = B_WEIGHTS;
  int32_t m, n, k, tm, tn, tk, aBytes, cBase, cBytes, bBase;
  int64_t weightOffset;    /* the whole B, in weights.bin */
  int32_t bBytes;          /* ceil(n / tn) * b_panel */
};

/* One kernel: its image in rv_programs.bin (offset, binBytes), its footprint
 * from the load address at run time (image, .bss, stack), and its slot in the
 * code buffer (slot bytes from the start, align(memBytes, 64) long). */
struct Kernel {
  uint32_t offset = 0, binBytes = 0, memBytes = 0, slot = 0;
};

/* spec/layout.py GemmPlan, the parts load.cpp and execute.cpp need. */
inline int32_t align8(int32_t v) { return (v + 7) & ~7; }
inline int32_t ceilDiv(int32_t a, int32_t b) { return (a + b - 1) / b; }
/* GemmPlan.b_panel: one column tile of B, all K chunks. */
inline int32_t bPanel(const Program &p) {
  int32_t kt = ceilDiv(p.k, p.tk), last = p.k - (kt - 1) * p.tk;
  return (kt - 1) * align8(p.tk * p.tn) + align8(last * p.tn);
}
/* GemmPlan.c_tile_stride(mi) and c_plane_bytes(): one K chunk's C. */
inline int32_t cTileStride(const Program &p, int32_t mi) {
  int32_t rows = p.m - mi * p.tm < p.tm ? p.m - mi * p.tm : p.tm;
  return align8(4 * rows * p.tn);
}
inline int32_t cPlane(const Program &p) {
  int32_t plane = 0, mt = ceilDiv(p.m, p.tm), nt = ceilDiv(p.n, p.tn);
  for (int32_t mi = 0; mi < mt; ++mi)
    plane += nt * cTileStride(p, mi);
  return plane;
}

struct PhaseStats {
  int64_t calls = 0, callMin = 0, callMax = 0;
  /* nanoseconds */
  int64_t prepareActivation = 0, prepareWeights = 0, npuRun = 0, reduceOutput = 0;
  int64_t npuRunCycles = 0, polls = 0, jobs = 0;
  int64_t prepareActivationBytes = 0, prepareWeightsBytes = 0, reduceOutputBytes = 0;
};

struct Event {
  int64_t index, phase, begin, end;
};

struct State {
  volatile uint32_t *mmio = nullptr;
  rv_npu_rt_buffer io{}, code{};
  const uint8_t *weights = nullptr;  /* weights.bin, mapped */
  size_t weightBytes = 0;
  std::vector<Program> programs;
  std::vector<Kernel> kernels;
  int64_t calls = 0, jobs = 0, cycles = 0, macs = 0, polls = 0;
  int32_t error = 0, errorProgram = -1;
  int64_t timeoutNs = 10000000000;
  std::string message;
  bool profile = false;
  std::vector<PhaseStats> phases;
  std::vector<Event> events;
  size_t eventCapacity = 0;
  int64_t eventsDropped = 0;
};

extern State rt;

/* load.cpp */
bool readTable(const std::string &dir, std::vector<Program> &programs, std::vector<Kernel> &kernels,
               int32_t limits[3], std::string &error);
/* pynq.cpp */
bool checkOverlay(volatile uint32_t *mmio, std::string &error);
/* Run program p's kernel once; A and B must already be in io. */
int32_t pynqRun(const Program &p);
/* profile.cpp */
int64_t nowNs();
void recordEvent(int64_t index, int64_t phase, int64_t begin, int64_t end);

} // namespace rv_npu_rt
#endif

#endif /* RV_NPU_RT_H */
