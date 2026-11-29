//===- allow_op.h - the operations risc_v_npu runs --------------*- C++ -*-===//
//
// The risc_v_npu delegate's claim rule: only the predicate that decides which
// operations the device runs. Header-only, upstream linalg, tensor and arith
// headers only, nothing generated and nothing else from this delegate, so
// the middle end (pynqo-middle-end, device assignment) includes it without
// the RISC-V lowering; each tool compiles it against its own MLIR. The
// risc_v_npu delegate (compile.cpp) checks its device module with the same
// predicate. src/test/tests/test_export_layering.py checks both rules.
//
// Copied from src/export/backend/delegates/npu/allow_op.h and renamed to
// mlir::rvnpu (risc_v_npu keeps its own copy; plan 2026-1112-003 section
// 6.2). Keep the two in step: both devices run the same matrix core.
//
//===----------------------------------------------------------------------===//
#ifndef BACKEND_DELEGATES_RISC_V_NPU_ALLOW_OP_H
#define BACKEND_DELEGATES_RISC_V_NPU_ALLOW_OP_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::rvnpu {
namespace detail {

inline bool isIntMatrix(Value v, unsigned width) {
  auto t = dyn_cast<RankedTensorType>(v.getType());
  return t && t.hasStaticShape() && t.getRank() == 2 &&
         t.getElementType().isInteger(width);
}

// A zero accumulator: linalg.fill of an integer constant 0 into an
// operand-free tensor.empty. The device's result is the product alone, so
// the delegate's only input is the activation.
inline bool isZeroInit(Value v) {
  auto fill = v.getDefiningOp<linalg::FillOp>();
  if (!fill || fill.getInputs().size() != 1 || fill.getOutputs().size() != 1)
    return false;
  auto zero = fill.getInputs()[0].getDefiningOp<arith::ConstantOp>();
  auto value = zero ? dyn_cast<IntegerAttr>(zero.getValue()) : IntegerAttr();
  auto empty = fill.getOutputs()[0].getDefiningOp<tensor::EmptyOp>();
  return value && value.getValue().isZero() && empty && empty->getNumOperands() == 0;
}

} // namespace detail

// An INT8 x INT8 -> INT32 linalg.matmul the device runs: no user-defined
// maps, two inputs, static 2-D operands, a right operand (the weight) defined
// by an arith.constant, and an accumulator that is linalg.fill of 0 on
// tensor.empty (the device returns the product alone). Pattern match only;
// nothing is rewritten.
inline bool isClaimable(Operation *op) {
  auto matmul = dyn_cast<linalg::MatmulOp>(op);
  if (!matmul || matmul.hasUserDefinedMaps() || matmul.getInputs().size() != 2)
    return false;
  Value x = matmul.getInputs()[0], w = matmul.getInputs()[1];
  Value acc = matmul.getOutputs()[0];
  return detail::isIntMatrix(x, 8) && detail::isIntMatrix(w, 8) &&
         detail::isIntMatrix(acc, 32) && w.getDefiningOp<arith::ConstantOp>() &&
         detail::isZeroInit(acc);
}

} // namespace mlir::rvnpu

#endif // BACKEND_DELEGATES_RISC_V_NPU_ALLOW_OP_H
