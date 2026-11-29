//===- runtime.h - the CVA6 runtime linked into every program ----*- C++ -*-===//
#ifndef BACKEND_DELEGATES_RISC_V_NPU_CODEGEN_RUNTIME_H
#define BACKEND_DELEGATES_RISC_V_NPU_CODEGEN_RUNTIME_H

#include "llvm/ADT/StringRef.h"

#include <string>

namespace mlir::rvnpu {

// The CVA6 runtime linked into every program (crt0.S and link.ld next to
// this file), embedded at build time. crt0Source() is preceded by
// mmioEquates(): `.equ` lines for the spec/mmio.h constants crt0.S uses, so
// the assembly needs no preprocessor.
llvm::StringRef crt0Source();
llvm::StringRef linkScript();
std::string mmioEquates();

} // namespace mlir::rvnpu

#endif // BACKEND_DELEGATES_RISC_V_NPU_CODEGEN_RUNTIME_H
