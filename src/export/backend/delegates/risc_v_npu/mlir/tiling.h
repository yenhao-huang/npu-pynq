//===- tiling.h - tile a GEMM for a matrix core ------------------*- C++ -*-===//
//
// tileGemm tiles one linalg.matmul on tensors into the job grid of a matrix
// core: tiles of [m, n, k] elements, loops in the order m -> k -> n. It knows
// nothing about the array size, a parameter block or MMIO: the caller passes
// the tile sizes (static attributes or dynamic index values, in any mix) and
// lowers the tiled matmul to its device afterwards. Upstream IR only (tensor,
// scf, arith, affine, linalg); no device dialect.
//
//===----------------------------------------------------------------------===//
#ifndef BACKEND_DELEGATES_RISC_V_NPU_MLIR_TILING_H
#define BACKEND_DELEGATES_RISC_V_NPU_MLIR_TILING_H

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::rvnpu {

// One job's extent in elements along M, N and K. Each is an IntegerAttr
// (static) or an index Value (dynamic); none may be zero. Nothing assumes
// m == n.
struct GemmTileSizes {
  OpFoldResult m, n, k;
};

// How to tile one GEMM. The loop order is fixed to m -> k -> n for now (the
// order the matrix core's jobs are issued in).
struct GemmTiling {
  GemmTileSizes tile;
};

// The tiled GEMM: three scf.for loops (each stepping by its tile size, from
// 0, nested m -> k -> n) and the innermost linalg.matmul, one tile of
// [mI, kC] x [kC, nI] -> [mI, nI] taken with tensor.extract_slice. A loop is
// null when its dimension is one static tile and the tiler made no loop.
struct TiledGemm {
  scf::ForOp mLoop, kLoop, nLoop;
  linalg::MatmulOp matmul;
};

// Tiles `matmul` (tensor semantics, 2-D operands) in place and replaces its
// result. Emits an error and fails on anything else.
FailureOr<TiledGemm> tileGemm(RewriterBase &rewriter, linalg::MatmulOp matmul,
                              const GemmTiling &tiling);

} // namespace mlir::rvnpu

#endif // BACKEND_DELEGATES_RISC_V_NPU_MLIR_TILING_H
