//===- pack.h - weights as the B tiles the NPU reads ------------*- C++ -*-===//
#ifndef BACKEND_DELEGATES_NPU_SPEC_PACK_H
#define BACKEND_DELEGATES_NPU_SPEC_PACK_H

#include "layout.h"

#include <cstdint>
#include <vector>

namespace mlir::npu {

// Pack: a [K, N] INT8 weight as the B tiles the NPU reads (spec/layout.py).
std::vector<int8_t> packB(const GemmPlan &plan, const int8_t *b);

} // namespace mlir::npu

#endif // BACKEND_DELEGATES_NPU_SPEC_PACK_H
