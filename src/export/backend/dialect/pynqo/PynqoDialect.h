//===- PynqoDialect.h - the pynqo dialect -----------------------*- C++ -*-===//
//
// The pynqo dialect (PynqoOps.td): pynqo.gemm, one matrix-core job. Shared by
// the delegates; built into pynqo-backend only (library PynqoDialect).
//
//===----------------------------------------------------------------------===//
#ifndef BACKEND_DIALECT_PYNQO_PYNQODIALECT_H
#define BACKEND_DIALECT_PYNQO_PYNQODIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "PynqoDialect.h.inc"

#define GET_OP_CLASSES
#include "PynqoOps.h.inc"

#endif // BACKEND_DIALECT_PYNQO_PYNQODIALECT_H
