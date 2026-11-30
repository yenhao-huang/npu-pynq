//===- programs.h - the risc_v_npu delegate's rv_programs.* -----*- C++ -*-===//
//
// Each claimed linalg.matmul (rvnpu::isClaimable, allow_op.h) as a task: its
// data block, given its plan (spec/layout.h) and where Pack (spec/pack.h) put
// its B tiles, and the kernel it runs, one RV32IMC kernel per GEMM shape
// (mlir/, issue #219); then rv_programs.* (format 4).
//
//===----------------------------------------------------------------------===//
#ifndef BACKEND_DELEGATES_RISC_V_NPU_PACKAGE_PROGRAMS_H
#define BACKEND_DELEGATES_RISC_V_NPU_PACKAGE_PROGRAMS_H

#include "../spec/layout.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mlir::rvnpu {

// One task's data block, as offsets from DATA_BASE (spec/layout.py
// DataLayout): A at aBase = 0, C at cBase, the task's whole B (bBytes =
// plan.bBytes()) at bBase, C and B each on the next 64-byte boundary. The
// driver stages the whole B at DATA_BASE + bBase and runs the task's kernel
// once; the kernel has every offset built in (no parameter block).
struct DataLayout {
  int64_t aBase, aBytes, cBase, cBytes, bBase, bBytes;
};

// Where a program's B comes from: weights.bin (the claim rule's weight form,
// packed at export), or the delegate's input buffer after A (the dynamic
// form: librv_npu_rt packs it at every call into the same layout, at bBase;
// weightOffset is then 0).
enum class BSource { Weights = 0, Input = 1 };

struct Program {
  int64_t id;
  GemmPlan plan;
  int64_t weightOffset;  // the task's B tiles in weights.bin
  DataLayout data;
  int64_t kernel = -1;   // index into the package's kernels
  BSource bSource = BSource::Weights;
};

// One compiled kernel: the flat image and what it uses from its load address
// while it runs (image, .bss and stack).
struct Kernel {
  std::vector<uint8_t> bytes;
  int64_t memBytes = 0;
};

// One claimed matmul (its plan, and where Pack put its B tiles) with its
// data block; `kernel` is set by the caller.
Program planProgram(int64_t id, const GemmPlan &plan, int64_t weightOffset);

// rv_programs.bin (the kernels' flat images, each zero-padded to a multiple
// of 8 bytes, in index order), rv_programs.txt (format 4, the table
// librv_npu_rt reads) and rv_programs.json (the same, for people and tools).
bool writePrograms(const std::string &dir, const Limits &limits,
                   const std::vector<Program> &programs, const std::vector<Kernel> &kernels,
                   std::string &error);

} // namespace mlir::rvnpu

#endif // BACKEND_DELEGATES_RISC_V_NPU_PACKAGE_PROGRAMS_H
