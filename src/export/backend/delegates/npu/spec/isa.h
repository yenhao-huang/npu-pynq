//===- isa.h - NPU ISA encoder ----------------------------------*- C++ -*-===//
//
// C++ port of the ISA encoding (src/vendors/npu_pynq/spec/isa.py) for one
// tiled GEMM (layout.h). The two must produce identical words; the tests
// check that.
//
//===----------------------------------------------------------------------===//
#ifndef BACKEND_DELEGATES_NPU_SPEC_ISA_H
#define BACKEND_DELEGATES_NPU_SPEC_ISA_H

#include "layout.h"

#include <cstdint>
#include <vector>

namespace mlir::npu {

// Appends the program for the whole of `plan` (without END): per (mi, kc),
// one REPEATed GEMM over the full-width column tiles, then the narrow last
// tile on its own. bBase is where the whole B (column tile 0's panel) sits;
// ADDR_B word indices are recorded in `bWords` so a loader can relocate them.
void encodeGemm(const GemmPlan &plan, int64_t aBase, int64_t bBase,
                int64_t cBase, std::vector<uint64_t> &words,
                std::vector<int64_t> &bWords);

uint64_t encodeEnd();

} // namespace mlir::npu

#endif // BACKEND_DELEGATES_NPU_SPEC_ISA_H
