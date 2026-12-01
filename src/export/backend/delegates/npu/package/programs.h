//===- programs.h - the npu delegate's programs.* ---------------*- C++ -*-===//
//
// Each claimed linalg.matmul (npu::isClaimable, allow_op.h) as an ISA
// program, given its plan (spec/layout.h) and where Pack (spec/pack.h) put
// its B tiles. The NPU runs K in chunks of tk = min(K, MAX_K); libnpu_rt sums
// the chunks, so the delegate's result is the full M x N product.
//
//===----------------------------------------------------------------------===//
#ifndef BACKEND_DELEGATES_NPU_PACKAGE_PROGRAMS_H
#define BACKEND_DELEGATES_NPU_PACKAGE_PROGRAMS_H

#include "../spec/layout.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mlir::npu {

// Encode: one claimed matmul as one ISA program over its whole B (no
// segments, issue #219). ADDR_B words hold offsets inside the task's B
// block (bBytes = plan.bBytes() from weightOffset in weights.bin); the
// loader relocates them to wherever that block is staged.
//
// Where a program's B comes from: weights.bin (the claim rule's weight form,
// packed at export), or the delegate's input buffer after A (the dynamic
// form: libnpu_rt packs it at every call into the same layout; weightOffset
// is then 0).
enum class BSource { Weights = 0, Input = 1 };

struct Program {
  int64_t id;
  GemmPlan plan;
  int64_t weightOffset;
  int64_t wordOffset, length;          // in programs.bin, END included
  std::vector<int64_t> relocations;    // ADDR_B words, relative to wordOffset
  BSource bSource = BSource::Weights;
};
Program encode(int64_t id, const GemmPlan &plan, int64_t weightOffset,
               std::vector<uint64_t> &words);

// programs.bin (little-endian words), programs.txt (format 3, the table
// libnpu_rt reads) and programs.json (the same, for people and tools).
bool writePrograms(const std::string &dir, const Limits &limits,
                   const std::vector<uint64_t> &words,
                   const std::vector<Program> &programs, std::string &error);

} // namespace mlir::npu

#endif // BACKEND_DELEGATES_NPU_PACKAGE_PROGRAMS_H
