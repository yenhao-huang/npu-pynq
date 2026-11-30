//===- pipeline.h - the pass pipelines of a risc_v_npu kernel ----*- C++ -*-===//
//
// The pass pipelines after mlir/tiling. They need the upstream passes
// registered (pynqo-backend calls registerAllPasses).
//
//===----------------------------------------------------------------------===//
#ifndef BACKEND_DELEGATES_RISC_V_NPU_MLIR_PIPELINE_H
#define BACKEND_DELEGATES_RISC_V_NPU_MLIR_PIPELINE_H

#include "linalg_to_pynqo.h"

#include "mlir/IR/BuiltinOps.h"

namespace mlir::rvnpu {

// The tiled kernel (tensors) -> memrefs: one-shot-bufferize, then cse,
// canonicalize and loop-invariant-code-motion. The tiled linalg.matmul stays
// a linalg.matmul on memref.subview tiles of the placeholder buffers (no
// convert-linalg-to-loops: each one is one NPU job). Bufferization writes C
// in place but leaves memref.copy between equal subviews (each tile's
// insert_slice); cse makes them self-copies, which canonicalize drops. The
// matmuls write memory, so the cleanup cannot drop them.
LogicalResult bufferize(ModuleOp module);

// convert-linalg-to-pynqo (mlir/linalg_to_pynqo.h): each tiled matmul -> one
// pynqo.gemm with the job's offsets in `layout`.
LogicalResult toPynqo(ModuleOp module, const JobLayout &layout);

// The kernel with pynqo.gemm -> the LLVM dialect, 32-bit index (RV32):
// canonicalize, cse, lower-affine, arith-expand, convert-scf-to-cf, then
// convert-pynqo-to-llvm (mlir/pynqo_to_llvm.h, with the upstream arith, cf
// and func conversions) and reconcile-unrealized-casts.
LogicalResult convertToLLVMDialect(ModuleOp module);

} // namespace mlir::rvnpu

#endif // BACKEND_DELEGATES_RISC_V_NPU_MLIR_PIPELINE_H
