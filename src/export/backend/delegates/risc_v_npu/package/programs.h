//===- programs.h - the risc_v_npu delegate's rv_programs.* -----*- C++ -*-===//
//
// Each claimed linalg.matmul (rvnpu::isClaimable, allow_op.h) as a task of
// the one parameterized RV32IMC kernel (mlir/lower_to_riscv.h, issue #206):
// its segments and data block, given its plan (spec/layout.h) and where Pack
// (spec/pack.h) put its B tiles; then rv_programs.* (plan 2026-1112-003
// section 6.2).
//
//===----------------------------------------------------------------------===//
#ifndef BACKEND_DELEGATES_RISC_V_NPU_PACKAGE_PROGRAMS_H
#define BACKEND_DELEGATES_RISC_V_NPU_PACKAGE_PROGRAMS_H

#include "../spec/layout.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mlir::rvnpu {

// One delegate's data block, as offsets from DATA_BASE (spec/layout.py
// DataLayout): the kernel's parameter block at 0 (RVNPU_PARAM_BYTES), A at
// aBase (= RVNPU_PARAM_BYTES), C at cBase, the staged B segment at bBase.
struct DataLayout {
  int64_t aBase, aBytes, cBase, cBytes, bBase, bBytes;
};

// One segment: the column tiles [niLo, niHi) whose B panels form one block
// of at most segmentBytes (the same split as npu_pynq's package/programs.cpp
// and spec/layout.py GemmPlan.segments). The driver stages that block at
// DATA_BASE + bBase, writes the segment's parameter block at DATA_BASE and
// runs the kernel.
struct Segment {
  int64_t niLo, niHi, weightOffset, bBytes, jobs;
};

struct Program {
  int64_t id;
  GemmPlan plan;
  int64_t weightOffset;
  DataLayout data;
  std::vector<Segment> segments;
};

// Split one claimed matmul (its plan, and where Pack put its B tiles) into
// segments and fix its data block.
Program planProgram(int64_t id, const GemmPlan &plan, int64_t weightOffset,
                    int64_t segmentBytes);

// rv_programs.bin (the kernel's flat binary, zero-padded to a multiple of 8
// bytes: bin_bytes), rv_programs.txt (format 2, the table librv_npu_rt reads)
// and rv_programs.json (the same, for people and tools). `memBytes` is what the kernel uses when it runs (image, .bss and
// stack). A package without programs may pass an empty binary and 0.
bool writePrograms(const std::string &dir, const Limits &limits,
                   int64_t segmentBytes, const std::vector<Program> &programs,
                   const std::vector<uint8_t> &binary, int64_t memBytes,
                   std::string &error);

} // namespace mlir::rvnpu

#endif // BACKEND_DELEGATES_RISC_V_NPU_PACKAGE_PROGRAMS_H
