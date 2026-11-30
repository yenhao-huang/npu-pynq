//===- subgraph.h - one risc_v_npu kernel per GEMM shape --------*- C++ -*-===//
//
// The first stage of a risc_v_npu kernel (issue #219): the claimed
// linalg.matmul of a delegate subgraph, static [M, K] x [K, N] -> [M, N], as
// the body of the kernel function crt0.S calls. Later stages: mlir/tiling
// (tileGemm), mlir/pipeline (bufferize), mlir/linalg_to_pynqo (each tile ->
// pynqo.gemm), mlir/pynqo_to_llvm (pynqo.gemm -> MMIO stores, then the LLVM
// dialect). There is no parameter block: one kernel per GEMM shape.
//
//===----------------------------------------------------------------------===//
#ifndef BACKEND_DELEGATES_RISC_V_NPU_MLIR_SUBGRAPH_H
#define BACKEND_DELEGATES_RISC_V_NPU_MLIR_SUBGRAPH_H

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"

#include "llvm/ADT/StringRef.h"

namespace mlir::rvnpu {

// The name of the function a kernel module defines; crt0.S calls it and
// stores its i32 result to DONE.
constexpr llvm::StringLiteral kEntryName = "rvnpu_main";

// A new module holding
//
//   func.func @rvnpu_main() -> i32 {
//     %a, %b, %c = placeholder operands: memref.alloc of the matmul's static
//                  types, as tensors (bufferization.to_tensor restrict)
//     %r = linalg.matmul ins(%a, %b) outs(%c)      a clone of `source`
//     bufferization.materialize_in_destination %r in restrict writable %c
//     %f = llvm.load volatile FENCE
//     return error bit ? error code : 0
//   }
//
// The operands are placeholders: the device reads A, B and C at the offsets
// mlir/linalg_to_pynqo computes (spec/layout), never through these buffers,
// and that stage erases them. materialize_in_destination gives the matmul a
// use, so nothing before then can drop it as dead, and makes bufferization
// write C in place (no copy). `source` is not changed.
OwningOpRef<ModuleOp> buildSubgraph(linalg::MatmulOp source);

} // namespace mlir::rvnpu

#endif // BACKEND_DELEGATES_RISC_V_NPU_MLIR_SUBGRAPH_H
