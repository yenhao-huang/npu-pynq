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

// Encode: one claimed matmul as an ISA program, split into segments whose weight
// blocks fit `segmentBytes`. ADDR_B words hold offsets inside each segment's
// block; the loader relocates them.
struct Segment {
  int64_t wordOffset, length, niLo, niHi, weightOffset, bBytes;
  std::vector<int64_t> relocations;
};
struct Program {
  int64_t id;
  GemmPlan plan;
  int64_t weightOffset;
  std::vector<Segment> segments;
};
Program encode(int64_t id, const GemmPlan &plan, int64_t weightOffset,
               int64_t segmentBytes, std::vector<uint64_t> &words);

// programs.bin (little-endian words), programs.txt (the table libnpu_rt
// reads) and programs.json (the same, for people and tools).
bool writePrograms(const std::string &dir, const Limits &limits,
                   int64_t segmentBytes, const std::vector<uint64_t> &words,
                   const std::vector<Program> &programs, std::string &error);

} // namespace mlir::npu

#endif // BACKEND_DELEGATES_NPU_PACKAGE_PROGRAMS_H
