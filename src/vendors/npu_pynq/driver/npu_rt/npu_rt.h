/* libnpu_rt: the NPU delegate backend.
 *
 * The runtime's __delegate__ dispatcher calls npu_rt_execute(index, buffers)
 * for every delegate id that belongs to the NPU. The library packs the INT8
 * input into A tiles, stages the program's whole B, runs its ISA program once
 * (no segments, issue #219), and unpacks the INT32
 * partial planes (one per K chunk) into the output, summing them: the output
 * is the M x N product. Two backends run programs:
 *
 *   PYNQ  the FPGA: PROG_ADDR / PROG_LEN / DATA_BASE, START, poll STATUS
 *   SIM   a C++ port of the ISA golden model (src/test/model/isa_sim.py) over
 *         host memory, for running packages on the export machine
 *
 * On the board the caller (src/runtime) loads the overlay and allocates the
 * physically contiguous buffers the NPU reaches in PYNQ's standard way, then
 * hands them over in npu_rt_platform; npu_rt_requirements says how large they
 * must be. Without a platform the library runs the simulator on host memory.
 */
#ifndef NPU_RT_H
#define NPU_RT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  void *virt;      /* CPU address */
  uint32_t phys;   /* what the NPU sees */
  uint32_t size;
} npu_rt_buffer;

typedef struct {
  volatile uint32_t *mmio;  /* the accelerator's register window */
  npu_rt_buffer io;         /* A tiles and C planes (uncached) */
  npu_rt_buffer stage;      /* one task's whole B at a time (uncached) */
  npu_rt_buffer code;       /* the relocated ISA programs */
} npu_rt_platform;

/* Bytes the package needs in io, stage and code. 0 on success. */
int npu_rt_requirements(const char *package_dir, uint32_t sizes[3]);

/* Read programs.txt / programs.bin, map weights.bin, relocate the programs.
 * platform == NULL runs the simulator. 0 on success; see npu_rt_error(). */
int npu_rt_load(const char *package_dir, const npu_rt_platform *platform);

/* Run program `index`: buffers[0] the INT8 M x K input (for a program whose B
 * comes from the input, b_source 1, the INT8 K x N B follows right after it),
 * buffers[1] the INT32 M x N output (the K planes summed, wrapping). 0 on
 * success, else the ISA error code. */
int npu_rt_execute(int64_t index, void **buffers, int count);

/* calls, jobs, cycles, macs, polls, error, error_program */
void npu_rt_stats(int64_t out[7]);

/* Phase profiling, off by default. enable != 0 clears the per-program phase
 * counters and starts recording; event_capacity > 0 also keeps up to that many
 * timeline events (later ones are counted as dropped). Times are
 * CLOCK_MONOTONIC nanoseconds, the clock Python's time.perf_counter_ns reads,
 * so phases and engine stages share one timeline. */
void npu_rt_profile(int enable, int64_t event_capacity);
int64_t npu_rt_program_count(void);

/* Per program `index`, NPU_RT_PHASE_FIELDS values, in order:
 *   m, n, k, calls, call_ns_min, call_ns_max,
 *   prepare_activation_ns, prepare_weights_ns, npu_run_ns, reduce_output_ns,
 *   npu_run_cycles, polls, jobs,
 *   prepare_activation_bytes, prepare_weights_bytes, reduce_output_bytes
 * Sums cover the successful calls since profiling was enabled. 0 on success. */
#define NPU_RT_PHASE_FIELDS 16
int npu_rt_phase_stats(int64_t index, int64_t out[NPU_RT_PHASE_FIELDS]);

/* Timeline events, NPU_RT_EVENT_FIELDS values each: program index, phase
 * (0 prepare_activation, 1 prepare_weights, 2 npu_run, 3 reduce_output),
 * begin_ns, end_ns, each once per call. Copies up
 * to `max` events into out and returns how many were recorded; *dropped gets
 * the number that did not fit the capacity. */
#define NPU_RT_EVENT_FIELDS 4
int64_t npu_rt_events(int64_t *out, int64_t max, int64_t *dropped);
const char *npu_rt_error(void);
void npu_rt_close(void);

#ifdef __cplusplus
}

#include <string>
#include <vector>

namespace npu_rt {

/* Where a program's B comes from (programs.txt b_source): weights.bin at
 * weight_offset, or the input buffer after A, packed here at every call into
 * the same tile layout (weight_offset is then 0). */
enum BSource : int32_t { B_WEIGHTS = 0, B_INPUT = 1 };

struct Program {
  int32_t m, n, k, tm, tn, tk, aBytes, cBase, cBytes;
  int32_t bSource = B_WEIGHTS;
  int32_t wordOffset, length;  /* the ISA program in programs.bin, END included */
  int64_t weightOffset;        /* the whole B, in weights.bin */
  int32_t bBytes;              /* ceil(n / tn) * b_panel */
};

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
  bool pynq = false;
  volatile uint32_t *mmio = nullptr;
  npu_rt_buffer io{}, stage{}, code{};
  std::vector<uint8_t> hostIo, hostStage, hostCode;  /* simulator memory */
  const uint8_t *weights = nullptr;                  /* weights.bin, mapped */
  size_t weightBytes = 0;
  std::vector<Program> programs;
  int64_t calls = 0, jobs = 0, cycles = 0, macs = 0, polls = 0;
  int32_t error = 0, errorProgram = -1;
  std::string message;
  bool profile = false;
  std::vector<PhaseStats> phases;  /* per program, while profiling */
  std::vector<Event> events;       /* reserved to the capacity */
  size_t eventCapacity = 0;
  int64_t eventsDropped = 0;
};

extern State rt;

/* load.cpp */
bool readTable(const std::string &dir, std::vector<Program> &programs,
               uint32_t &words, int32_t limits[3], std::string &error);
/* pynq.cpp */
int32_t pynqRun(const Program &program);
/* sim.cpp */
int32_t simRun(const uint64_t *words, int32_t length, uint32_t dataBase);
/* profile.cpp */
int64_t nowNs();
void recordEvent(int64_t index, int64_t phase, int64_t begin, int64_t end);

} // namespace npu_rt
#endif

#endif /* NPU_RT_H */
