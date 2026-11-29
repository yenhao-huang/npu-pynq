//===- lower_to_riscv.h - the risc_v_npu kernel ------------------*- C++ -*-===//
//
// LowerToRiscv replaces npu_pynq's ISA encoder with one parameterized RV32IMC
// kernel per package (issue #206) that issues every task's jobs through the
// CVA6 MMIO window (spec/mmio.h), reading the task and segment from a
// parameter block at DATA_BASE. Nothing here includes the back end.
//
//===----------------------------------------------------------------------===//
#ifndef BACKEND_DELEGATES_RISC_V_NPU_MLIR_LOWER_TO_RISCV_H
#define BACKEND_DELEGATES_RISC_V_NPU_MLIR_LOWER_TO_RISCV_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"

#include "llvm/ADT/StringRef.h"

namespace mlir::rvnpu {

// The name of the function the kernel module defines; crt0.S calls it and
// stores its i32 result to DONE.
constexpr llvm::StringLiteral kEntryName = "rvnpu_main";

// LowerToRiscv: the kernel, one module per package holding
//
//   func.func @rvnpu_main() -> i32
//
// in scf / arith / func / llvm. It reads DATA_BASE (a volatile MMIO load),
// the RVNPU_PARAM_* words of the parameter block there (plain loads), issues
// the segment's jobs in the order npu_pynq's encodeGemm does (mi, kc, ni)
// with volatile MMIO stores, then reads FENCE and returns the MMIO error code
// (0 = success). It runs any Program and segment whose parameter block the
// driver wrote.
OwningOpRef<ModuleOp> lowerToRiscv(MLIRContext *context);

// Upstream conversions from a LowerToRiscv module to the LLVM dialect
// (32-bit index, as RV32).
LogicalResult convertToLLVMDialect(ModuleOp module);

} // namespace mlir::rvnpu

#endif // BACKEND_DELEGATES_RISC_V_NPU_MLIR_LOWER_TO_RISCV_H
