//===- linalg_to_pynqo.h - tiled linalg.matmul -> pynqo.gemm ----*- C++ -*-===//
#ifndef BACKEND_DELEGATES_RISC_V_NPU_MLIR_LINALG_TO_PYNQO_H
#define BACKEND_DELEGATES_RISC_V_NPU_MLIR_LINALG_TO_PYNQO_H

#include "../spec/layout.h"

#include "mlir/Pass/Pass.h"

#include <memory>

namespace mlir::rvnpu {

// Where one GEMM's operands sit in the device's data block (byte offsets from
// DATA_BASE; package/programs.h DataLayout), the plan whose tiles they hold,
// and the array's limits.
struct JobLayout {
  GemmPlan plan;
  Limits limits;
  int64_t aBase, cBase, bBase;
};

// convert-linalg-to-pynqo: every linalg.matmul of the bufferized, tiled
// kernel (a tile [mI, kC] x [kC, nI] of the placeholder buffers, taken with
// memref.subview inside the m, k and n tile loops of mlir/tiling) becomes
//
//   pynqo.gemm mI, nI, kC, a, b, c
//     a = aBase + mi * KT * align(TM * TK) + kc * align(mI * TK)
//     b = bBase + ni * B_PANEL + kc * align(TK * TN)
//     c = cBase + kc * C_PLANE + mi * NT * align(4 * TM * TN) + ni * align(4 * mI * TN)
//
// with the offsets of spec/layout: A and C tiles not padded, 8-byte aligned;
// B as column-tile panels; one C plane per K chunk, which the driver sums.
// The accumulation of every K tile into one C tile in the IR is the
// schedule; the planes are what the hardware writes. mi, kc and ni are tile
// indices: each tile loop gets an index counter (an extra iter_arg), so no
// division is needed. Loops are told apart by what they index. Then the
// placeholders, subviews and loop-carried buffers are dropped (canonicalize,
// cse). The pass fails if any memref, tensor, bufferization or linalg op is
// left, or on any IR it does not expect: a tile not taken by a unit-stride
// memref.subview of a placeholder, loops not stepping by the plan's tile
// sizes from 0, or inconsistent tile sizes.
std::unique_ptr<Pass> createConvertLinalgToPynqoPass(const JobLayout &layout);

} // namespace mlir::rvnpu

#endif // BACKEND_DELEGATES_RISC_V_NPU_MLIR_LINALG_TO_PYNQO_H
