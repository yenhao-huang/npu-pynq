//===- pynqo_to_llvm.cpp - pynqo.gemm -> CVA6 MMIO stores ------------------===//
#include "pynqo_to_llvm.h"

#include "../../../dialect/pynqo/PynqoDialect.h"
#include "../spec/mmio.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;

namespace {

// The attribute marking the DATA_BASE load each job-issuing function gets.
constexpr llvm::StringLiteral kDataBaseAttr = "rvnpu.data_base";

Value constant(OpBuilder &b, Location loc, int64_t v) {
  return LLVM::ConstantOp::create(b, loc, b.getI32Type(),
                                  b.getI32IntegerAttr(static_cast<int32_t>(v)));
}

Value mmio(OpBuilder &b, Location loc, int64_t reg) {
  return LLVM::IntToPtrOp::create(b, loc, LLVM::LLVMPointerType::get(b.getContext()),
                                  constant(b, loc, static_cast<int64_t>(RVNPU_MMIO_BASE) + reg));
}

// The DATA_BASE load of the function holding `op`.
Value dataBase(Operation *op) {
  Operation *fn = op;
  while (fn && !fn->hasTrait<OpTrait::IsIsolatedFromAbove>())
    fn = fn->getParentOp();
  if (!fn || fn->getNumRegions() == 0 || fn->getRegion(0).empty())
    return {};
  for (Operation &candidate : fn->getRegion(0).front())
    if (candidate.hasAttr(kDataBaseAttr))
      return candidate.getResult(0);
  return {};
}

struct GemmLowering : public ConvertOpToLLVMPattern<pynqo::GemmOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(pynqo::GemmOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Value db = dataBase(op);
    if (!db)
      return rewriter.notifyMatchFailure(op, "no DATA_BASE load in the enclosing function");
    Location loc = op.getLoc();
    auto store = [&](int64_t reg, Value v) {
      LLVM::StoreOp::create(rewriter, loc, v, mmio(rewriter, loc, reg), /*alignment=*/4,
                            /*isVolatile=*/true);
    };
    auto add = [&](Value x, Value y) { return LLVM::AddOp::create(rewriter, loc, x, y); };
    Value shapeMN = LLVM::OrOp::create(
        rewriter, loc, adaptor.getM(),
        LLVM::ShlOp::create(rewriter, loc, adaptor.getN(),
                            constant(rewriter, loc, RVNPU_SHAPE_N_SHIFT)));
    store(RVNPU_MMIO_SHAPE_K, adaptor.getK());
    store(RVNPU_MMIO_ADDR_A, add(db, adaptor.getA()));
    store(RVNPU_MMIO_SHAPE_MN, shapeMN);
    store(RVNPU_MMIO_ADDR_B, add(db, adaptor.getB()));
    store(RVNPU_MMIO_ADDR_C, add(db, adaptor.getC()));
    store(RVNPU_MMIO_DOORBELL, constant(rewriter, loc, 1));
    rewriter.eraseOp(op);
    return success();
  }
};

class ConvertPynqoToLLVM : public PassWrapper<ConvertPynqoToLLVM, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertPynqoToLLVM)

  StringRef getArgument() const override { return "convert-pynqo-to-llvm"; }
  StringRef getDescription() const override {
    return "pynqo.gemm -> CVA6 MMIO stores, with arith, cf and func to the LLVM dialect";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *context = &getContext();
    // DATA_BASE, once per function that issues jobs, at its entry.
    for (auto fn : module.getOps<func::FuncOp>()) {
      bool issuesJobs =
          fn.walk([](pynqo::GemmOp) { return WalkResult::interrupt(); }).wasInterrupted();
      if (fn.isExternal() || !issuesJobs)
        continue;
      OpBuilder b = OpBuilder::atBlockBegin(&fn.front());
      Location loc = fn.getLoc();
      auto load = LLVM::LoadOp::create(b, loc, b.getI32Type(),
                                       mmio(b, loc, RVNPU_MMIO_DATA_BASE), /*alignment=*/4,
                                       /*isVolatile=*/true);
      load->setAttr(kDataBaseAttr, b.getUnitAttr());
    }

    LowerToLLVMOptions options(context);
    options.overrideIndexBitwidth(32);
    LLVMTypeConverter converter(context, options);
    RewritePatternSet patterns(context);
    arith::populateArithToLLVMConversionPatterns(converter, patterns);
    cf::populateControlFlowToLLVMConversionPatterns(converter, patterns);
    populateFuncToLLVMConversionPatterns(converter, patterns);
    patterns.add<GemmLowering>(converter);
    LLVMConversionTarget target(*context);
    target.addLegalOp<ModuleOp>();
    if (failed(applyFullConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> mlir::rvnpu::createConvertPynqoToLLVMPass() {
  return std::make_unique<ConvertPynqoToLLVM>();
}
