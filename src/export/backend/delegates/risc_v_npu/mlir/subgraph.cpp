//===- subgraph.cpp - one risc_v_npu kernel per GEMM shape ----------------===//
#include "subgraph.h"

#include "../../../dialect/pynqo/PynqoDialect.h"
#include "../spec/mmio.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"

using namespace mlir;

OwningOpRef<ModuleOp> mlir::rvnpu::buildSubgraph(linalg::MatmulOp source) {
  MLIRContext *context = source.getContext();
  context->loadDialect<arith::ArithDialect, bufferization::BufferizationDialect,
                       func::FuncDialect, linalg::LinalgDialect, LLVM::LLVMDialect,
                       memref::MemRefDialect, pynqo::PynqoDialect, scf::SCFDialect,
                       tensor::TensorDialect>();
  Location loc = NameLoc::get(StringAttr::get(context, "rvnpu.kernel"));
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder b(context);
  b.setInsertionPointToEnd(module->getBody());
  auto fn = func::FuncOp::create(b, loc, kEntryName, b.getFunctionType({}, {b.getI32Type()}));
  b.setInsertionPointToStart(fn.addEntryBlock());

  // Placeholder operands with the matmul's static types.
  auto placeholder = [&](Value like, bool writable, Value &buffer) -> Value {
    auto type = cast<RankedTensorType>(like.getType());
    buffer = memref::AllocOp::create(b, loc, MemRefType::get(type.getShape(), type.getElementType()));
    return bufferization::ToTensorOp::create(b, loc, type, buffer, b.getUnitAttr(),
                                             writable ? b.getUnitAttr() : UnitAttr());
  };
  Value aBuf, bBuf, cBuf;
  IRMapping map;
  map.map(source.getDpsInputOperand(0)->get(),
          placeholder(source.getDpsInputOperand(0)->get(), false, aBuf));
  map.map(source.getDpsInputOperand(1)->get(),
          placeholder(source.getDpsInputOperand(1)->get(), false, bBuf));
  map.map(source.getDpsInitOperand(0)->get(),
          placeholder(source.getDpsInitOperand(0)->get(), true, cBuf));
  Operation *matmul = b.clone(*source.getOperation(), map);
  bufferization::MaterializeInDestinationOp::create(b, loc, Type(), matmul->getResult(0), cBuf,
                                                    /*restrict=*/true, /*writable=*/true);

  // Exit: FENCE returns once every issued job is written back, or a fault is
  // latched; a latched fault also wins over the DONE code in hardware.
  auto i32 = [&](int64_t v) -> Value {
    return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(static_cast<int32_t>(v)));
  };
  Value fencePtr = LLVM::IntToPtrOp::create(
      b, loc, LLVM::LLVMPointerType::get(context),
      i32(static_cast<int64_t>(RVNPU_MMIO_BASE) + RVNPU_MMIO_FENCE));
  Value fence = LLVM::LoadOp::create(b, loc, b.getI32Type(), fencePtr, /*alignment=*/4,
                                     /*isVolatile=*/true);
  Value failed = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne,
                                       arith::AndIOp::create(b, loc, fence, i32(RVNPU_STATUS_ERROR)),
                                       i32(0));
  Value code = arith::AndIOp::create(
      b, loc, arith::ShRUIOp::create(b, loc, fence, i32(RVNPU_STATUS_ERROR_CODE_SHIFT)),
      i32(RVNPU_STATUS_ERROR_CODE_MASK));
  Value result = arith::SelectOp::create(b, loc, failed, code, i32(RVNPU_DONE_SUCCESS));
  func::ReturnOp::create(b, loc, result);
  return module;
}
