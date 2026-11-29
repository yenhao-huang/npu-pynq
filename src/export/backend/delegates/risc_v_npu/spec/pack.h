//===- pack.h - weights as the B tiles the NPU reads (risc_v_npu) *- C++ -*-===//
#ifndef BACKEND_DELEGATES_RISC_V_NPU_SPEC_PACK_H
#define BACKEND_DELEGATES_RISC_V_NPU_SPEC_PACK_H

#include "layout.h"

#include <cstdint>
#include <vector>

namespace mlir::rvnpu {

// Pack: a [K, N] INT8 weight as the B tiles the NPU reads (spec/layout.py).
std::vector<int8_t> packB(const GemmPlan &plan, const int8_t *b);

} // namespace mlir::rvnpu

#endif // BACKEND_DELEGATES_RISC_V_NPU_SPEC_PACK_H
