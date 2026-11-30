//===- pynqo_to_llvm.h - pynqo.gemm -> CVA6 MMIO stores ----------*- C++ -*-===//
#ifndef BACKEND_DELEGATES_RISC_V_NPU_MLIR_PYNQO_TO_LLVM_H
#define BACKEND_DELEGATES_RISC_V_NPU_MLIR_PYNQO_TO_LLVM_H

#include "mlir/Pass/Pass.h"

#include <memory>

namespace mlir::rvnpu {

// convert-pynqo-to-llvm: the kernel (func, arith, cf, llvm and pynqo.gemm;
// scf and affine already lowered) -> the LLVM dialect, 32-bit index (RV32).
// Each function that issues jobs first reads DATA_BASE once (a volatile MMIO
// load at entry); every pynqo.gemm m, n, k, a, b, c becomes the volatile
// stores of one job through the CVA6 MMIO window (spec/mmio.h):
//
//   SHAPE_K = k        ADDR_A = DATA_BASE + a
//   SHAPE_MN = m | n << RVNPU_SHAPE_N_SHIFT
//   ADDR_B = DATA_BASE + b     ADDR_C = DATA_BASE + c     DOORBELL = 1
//
// One full conversion, together with the upstream arith, cf and func to LLVM
// patterns. All six registers are written per job (the registers keep their
// values, so hoisting SHAPE_K and ADDR_A would only save stores; the job list
// is the same).
std::unique_ptr<Pass> createConvertPynqoToLLVMPass();

} // namespace mlir::rvnpu

#endif // BACKEND_DELEGATES_RISC_V_NPU_MLIR_PYNQO_TO_LLVM_H
