//===- pipeline.cpp - the pass pipelines of a risc_v_npu kernel -----------===//
//
// expand-strided-metadata is not needed: convert-linalg-to-pynqo leaves no
// memref behind (the job offsets come from spec/layout, not from memref
// descriptors).
//
//===----------------------------------------------------------------------===//

#include "pipeline.h"

#include "pynqo_to_llvm.h"

#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"

using namespace mlir;

namespace {

LogicalResult run(PassManager &pm, ModuleOp module, llvm::StringRef pipeline) {
  if (failed(parsePassPipeline(pipeline, pm)))
    return module.emitError("bad risc_v_npu pass pipeline: ") << pipeline;
  return success();
}

} // namespace

LogicalResult mlir::rvnpu::bufferize(ModuleOp module) {
  PassManager pm(module.getContext());
  if (failed(run(pm, module, "one-shot-bufferize,cse,canonicalize,loop-invariant-code-motion")))
    return failure();
  return pm.run(module);
}

LogicalResult mlir::rvnpu::toPynqo(ModuleOp module, const JobLayout &layout) {
  PassManager pm(module.getContext());
  pm.addPass(createConvertLinalgToPynqoPass(layout));
  return pm.run(module);
}

LogicalResult mlir::rvnpu::convertToLLVMDialect(ModuleOp module) {
  PassManager pm(module.getContext());
  if (failed(run(pm, module, "canonicalize,cse,lower-affine,arith-expand,convert-scf-to-cf")))
    return failure();
  pm.addPass(createConvertPynqoToLLVMPass());
  if (failed(parsePassPipeline("reconcile-unrealized-casts", pm)))
    return module.emitError("bad risc_v_npu pass pipeline");
  return pm.run(module);
}
