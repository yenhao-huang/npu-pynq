//===- linalg_to_pynqo.cpp - tiled linalg.matmul -> pynqo.gemm ------------===//
#include "linalg_to_pynqo.h"

#include "../../../dialect/pynqo/PynqoDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"

#include "llvm/ADT/DenseMap.h"

#include <optional>

using namespace mlir;
using namespace mlir::rvnpu;

namespace {

bool same(OpFoldResult x, OpFoldResult y) { return isEqualConstantIntOrValue(x, y); }

scf::ForOp loopOf(OpFoldResult offset) {
  auto value = dyn_cast<Value>(offset);
  return value ? scf::getForInductionVarOwner(value) : scf::ForOp();
}

// A matmul operand as a tile of its buffer: a rank-2 memref.subview with unit
// strides, or the whole static buffer when the tile covers it (a dimension of
// one tile everywhere, the subview folded away), possibly through a
// memref.cast.
struct Tile {
  SmallVector<OpFoldResult> offsets, sizes;
  Value source;
};
std::optional<Tile> tileOf(Builder &b, Value operand) {
  if (auto subview = operand.getDefiningOp<memref::SubViewOp>()) {
    if (subview.getSourceType().getRank() != 2 || subview.getType().getRank() != 2)
      return std::nullopt;
    for (OpFoldResult stride : subview.getMixedStrides())
      if (!isConstantIntValue(stride, 1))
        return std::nullopt;
    return Tile{subview.getMixedOffsets(), subview.getMixedSizes(), subview.getSource()};
  }
  while (auto cast = operand.getDefiningOp<memref::CastOp>())
    operand = cast.getSource();
  auto type = dyn_cast<MemRefType>(operand.getType());
  if (!type || type.getRank() != 2 || !type.hasStaticShape())
    return std::nullopt;
  return Tile{{b.getIndexAttr(0), b.getIndexAttr(0)},
              {b.getIndexAttr(type.getDimSize(0)), b.getIndexAttr(type.getDimSize(1))},
              operand};
}

// Whether a tile is taken straight from a placeholder buffer (a
// memref.alloc), possibly through loop-carried buffers (scf.for iter_args).
bool isPlaceholder(Value source) {
  while (auto arg = dyn_cast<BlockArgument>(source)) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    OpOperand *init = loop ? loop.getTiedLoopInit(arg) : nullptr;
    if (!init)
      return false;
    source = init->get();
  }
  return source.getDefiningOp<memref::AllocOp>() != nullptr;
}

// Index arithmetic for the offsets.
class Index {
public:
  Index(OpBuilder &b, Location loc) : b(b), loc(loc) {}
  Value c(int64_t v) { return arith::ConstantIndexOp::create(b, loc, v); }
  Value of(OpFoldResult x) { return getValueOrCreateConstantIndexOp(b, loc, x); }
  Value add(Value x, Value y) { return arith::AddIOp::create(b, loc, x, y); }
  Value mul(Value x, Value y) { return arith::MulIOp::create(b, loc, x, y); }
  Value mul(Value x, int64_t y) { return mul(x, c(y)); }
  // align(x, 8) for a non-negative x.
  Value align8(Value x) { return arith::AndIOp::create(b, loc, add(x, c(7)), c(~int64_t{7})); }

private:
  OpBuilder &b;
  Location loc;
};

class ConvertLinalgToPynqo
    : public PassWrapper<ConvertLinalgToPynqo, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertLinalgToPynqo)

  explicit ConvertLinalgToPynqo(const JobLayout &layout) : layout(layout) {}

  StringRef getArgument() const override { return "convert-linalg-to-pynqo"; }
  StringRef getDescription() const override {
    return "Tiled linalg.matmul on placeholder subviews -> pynqo.gemm (risc_v_npu layout)";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, pynqo::PynqoDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<linalg::MatmulOp> matmuls;
    module.walk([&](linalg::MatmulOp op) { matmuls.push_back(op); });
    if (matmuls.empty()) {
      module.emitError("convert-linalg-to-pynqo: no tiled linalg.matmul");
      return signalPassFailure();
    }
    IRRewriter rewriter(module.getContext());
    for (linalg::MatmulOp matmul : matmuls)
      if (failed(lowerJob(rewriter, matmul)))
        return signalPassFailure();

    // The placeholders, subviews and loop-carried buffers are dead now.
    OpPassManager cleanup(ModuleOp::getOperationName());
    if (failed(parsePassPipeline("canonicalize,cse", cleanup)) ||
        failed(runPipeline(cleanup, module)))
      return signalPassFailure();
    WalkResult left = module.walk([&](Operation *op) {
      llvm::StringRef dialect = op->getName().getDialectNamespace();
      if (dialect == "memref" || dialect == "tensor" || dialect == "bufferization" ||
          dialect == "linalg") {
        op->emitError("convert-linalg-to-pynqo: left after lowering the jobs");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (left.wasInterrupted())
      signalPassFailure();
  }

private:
  // The index counter of `loop` (0, 1, ... per iteration), added on first use.
  Value counter(IRRewriter &rewriter, scf::ForOp loop) {
    if (Value existing = counters.lookup(loop))
      return existing;
    rewriter.setInsertionPoint(loop);
    Value zero = arith::ConstantIndexOp::create(rewriter, loop.getLoc(), 0);
    auto grown = cast<scf::ForOp>(
        cast<LoopLikeOpInterface>(loop.getOperation())
            .replaceWithAdditionalYields(
                rewriter, {zero}, /*replaceInitOperandUsesInLoop=*/false,
                [](OpBuilder &b, Location loc, ArrayRef<BlockArgument> args) {
                  Value one = arith::ConstantIndexOp::create(b, loc, 1);
                  return SmallVector<Value>{arith::AddIOp::create(b, loc, args.front(), one)};
                })
            ->getOperation());
    Value count = grown.getRegionIterArgs().back();
    counters[grown] = count;
    return count;
  }

  // Whether `loop` steps by `size` from 0.
  static bool stepsBy(scf::ForOp loop, int64_t size) {
    return isConstantIntValue(loop.getStep(), size) &&
           isConstantIntValue(loop.getLowerBound(), 0);
  }

  LogicalResult lowerJob(IRRewriter &rewriter, linalg::MatmulOp matmul) {
    auto fail = [&](const char *what) {
      return matmul.emitError("convert-linalg-to-pynqo: ") << what;
    };
    const GemmPlan &p = layout.plan;
    if (!matmul.hasPureBufferSemantics())
      return fail("expected a bufferized linalg.matmul (run bufferize first)");
    auto a = tileOf(rewriter, matmul.getDpsInputOperand(0)->get());
    auto b = tileOf(rewriter, matmul.getDpsInputOperand(1)->get());
    auto c = tileOf(rewriter, matmul.getDpsInitOperand(0)->get());
    if (!a || !b || !c)
      return fail("expected A, B and C tiles taken with unit-stride rank-2 memref.subview");
    if (!isPlaceholder(a->source) || !isPlaceholder(b->source) || !isPlaceholder(c->source))
      return fail("expected each tile to be taken from a placeholder memref.alloc");
    auto &aOff = a->offsets, &bOff = b->offsets, &cOff = c->offsets;
    auto &aSize = a->sizes, &bSize = b->sizes, &cSize = c->sizes;

    // The tile loops, by what they index: the m loop's induction variable is
    // the row offset of A and C, and so on. A dimension of one static tile
    // may have no loop (the tiler or canonicalize dropped it); its offset is
    // then a constant multiple of the tile size.
    if (!same(aOff[0], cOff[0]) || !same(aOff[1], bOff[0]) || !same(bOff[1], cOff[1]))
      return fail("expected A, B and C tiles at the same row, depth and column");
    struct Dim {
      scf::ForOp loop;
      int64_t first = 0;
    };
    auto dim = [&](OpFoldResult offset, int64_t size) -> std::optional<Dim> {
      if (auto c = getConstantIntValue(offset)) {
        if (*c % size)
          return std::nullopt;
        return Dim{{}, *c / size};
      }
      scf::ForOp loop = loopOf(offset);
      if (!loop || !stepsBy(loop, size))
        return std::nullopt;
      return Dim{loop, 0};
    };
    auto m = dim(aOff[0], p.tm), k = dim(aOff[1], p.tk), n = dim(bOff[1], p.tn);
    if (!m || !k || !n)
      return fail("expected each tile offset to be the induction variable of a loop stepping "
                  "by the plan's tile size from 0, or a multiple of that size");
    if ((m->loop && (m->loop == k->loop || m->loop == n->loop)) ||
        (k->loop && k->loop == n->loop))
      return fail("expected one loop per tiled dimension");
    // The job's shape: [mI, kC] x [kC, nI] -> [mI, nI].
    if (!same(aSize[0], cSize[0]) || !same(aSize[1], bSize[0]) || !same(bSize[1], cSize[1]))
      return fail("expected tiles [mI, kC] x [kC, nI] -> [mI, nI]");

    // Counters first: each rebuilds its loop (the inner loops are moved, not
    // rebuilt, so their handles stay valid).
    Value counts[3];
    Dim *dims[3] = {&*m, &*k, &*n};
    for (int d = 0; d < 3; ++d)
      if (dims[d]->loop)
        counts[d] = counter(rewriter, dims[d]->loop);
    rewriter.setInsertionPoint(matmul);
    Location loc = matmul.getLoc();
    Index e(rewriter, loc);
    auto index = [&](int d) { return dims[d]->loop ? counts[d] : e.c(dims[d]->first); };
    Value mi = index(0), kc = index(1), ni = index(2);
    Value mI = e.of(aSize[0]), kC = e.of(aSize[1]), nI = e.of(bSize[1]);
    // spec/layout GemmPlan aOffset, bOffset and cOffset, plus the bases.
    Value aOffset = e.add(e.c(layout.aBase),
                          e.add(e.mul(mi, p.kt() * align(p.tm * p.tk)),
                                e.mul(kc, e.align8(e.mul(mI, p.tk)))));
    Value bOffset = e.add(e.c(layout.bBase),
                          e.add(e.mul(ni, p.bPanel()), e.mul(kc, align(p.tk * p.tn))));
    Value cOffset = e.add(
        e.c(layout.cBase),
        e.add(e.add(e.mul(kc, p.cPlaneBytes()), e.mul(mi, p.nt() * align(4 * p.tm * p.tn))),
              e.mul(ni, e.align8(e.mul(mI, 4 * p.tn)))));
    pynqo::GemmOp::create(rewriter, loc, mI, nI, kC, aOffset, bOffset, cOffset,
                          rewriter.getI64IntegerAttr(layout.limits.rows),
                          rewriter.getI64IntegerAttr(layout.limits.columns),
                          rewriter.getI64IntegerAttr(layout.limits.maxK));
    rewriter.eraseOp(matmul);
    return success();
  }

  JobLayout layout;
  llvm::DenseMap<Operation *, Value> counters;
};

} // namespace

std::unique_ptr<Pass> mlir::rvnpu::createConvertLinalgToPynqoPass(const JobLayout &layout) {
  return std::make_unique<ConvertLinalgToPynqo>(layout);
}
