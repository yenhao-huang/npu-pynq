//===- tiling.cpp - tile a GEMM for a matrix core -------------------------===//
//
// scf::tileUsingSCF with tile sizes [m, n, k] over the matmul's iteration
// space (m, n, k) and the interchange [0, 2, 1], so the loops nest
// m -> k -> n. K is tiled as an ordinary (full-reduction) loop: each K tile is
// a separate matmul on the same C tile, which is the schedule; how a device
// combines the K partial results (accumulate in place, or one C plane per K
// tile) is the device lowering's business.
//
// The loops are told apart by what they index, not by their position in
// SCFTilingResult::loops: the m loop's induction variable is the row offset
// of the A tile, the k loop's its column offset, the n loop's the column
// offset of the B tile.
//
//===----------------------------------------------------------------------===//

#include "tiling.h"

#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/TilingInterface.h"

using namespace mlir;
using namespace mlir::rvnpu;

namespace {

bool isValidTileSize(OpFoldResult size) {
  if (auto value = dyn_cast<Value>(size))
    return value.getType().isIndex();
  auto constant = getConstantIntValue(size);
  return constant && *constant > 0;
}

// The scf.for whose induction variable `offset` is, or null.
scf::ForOp loopOf(OpFoldResult offset) {
  auto value = dyn_cast<Value>(offset);
  return value ? scf::getForInductionVarOwner(value) : scf::ForOp();
}

} // namespace

FailureOr<TiledGemm> mlir::rvnpu::tileGemm(RewriterBase &rewriter, linalg::MatmulOp matmul,
                                           const GemmTiling &tiling) {
  if (!matmul.hasPureTensorSemantics() || matmul.getNumDpsInputs() != 2 ||
      matmul.getNumDpsInits() != 1) {
    return matmul.emitError("tileGemm: expected a linalg.matmul on tensors");
  }
  for (OpFoldResult size : {tiling.tile.m, tiling.tile.n, tiling.tile.k})
    if (!size || !isValidTileSize(size))
      return matmul.emitError("tileGemm: tile sizes must be positive constants or index values");

  Location loc = matmul.getLoc();
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(matmul);

  // The iteration dims are (m, n, k); interchange to loops m -> k -> n.
  scf::SCFTilingOptions options;
  options.setLoopType(scf::SCFTilingOptions::LoopType::ForOp)
      .setTileSizes({tiling.tile.m, tiling.tile.n, tiling.tile.k})
      .setInterchange({0, 2, 1});
  FailureOr<scf::SCFTilingResult> tiled =
      scf::tileUsingSCF(rewriter, cast<TilingInterface>(matmul.getOperation()), options);
  if (failed(tiled))
    return matmul.emitError("tileGemm: tileUsingSCF failed");
  rewriter.replaceOp(matmul, tiled->replacements);

  auto tile = dyn_cast_or_null<linalg::MatmulOp>(
      tiled->tiledOps.empty() ? nullptr : tiled->tiledOps.back());
  auto aTile = tile ? tile.getDpsInputOperand(0)->get().getDefiningOp<tensor::ExtractSliceOp>()
                    : tensor::ExtractSliceOp();
  auto bTile = tile ? tile.getDpsInputOperand(1)->get().getDefiningOp<tensor::ExtractSliceOp>()
                    : tensor::ExtractSliceOp();
  if (!tile || !aTile || !bTile)
    return emitError(loc, "tileGemm: expected one tiled linalg.matmul");
  TiledGemm result{loopOf(aTile.getMixedOffsets()[0]), loopOf(aTile.getMixedOffsets()[1]),
                   loopOf(bTile.getMixedOffsets()[1]), tile};
  // A dimension with a single static tile may have no loop (its offset is a
  // constant); the loops there are must be the tiler's, nested m -> k -> n.
  SmallVector<Operation *> expected, got;
  for (scf::ForOp loop : {result.mLoop, result.kLoop, result.nLoop})
    if (loop)
      expected.push_back(loop);
  for (LoopLikeOpInterface loop : tiled->loops)
    got.push_back(loop.getOperation());
  if (expected != got)
    return emitError(loc, "tileGemm: the tile loops are not nested m -> k -> n");
  return result;
}
