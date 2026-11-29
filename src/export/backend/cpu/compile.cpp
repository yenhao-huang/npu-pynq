//===- compile.cpp - the CPU graph to model.so per target -----------------===//
//
// Wires the CPU stages: delegate_abi/ (the __delegate__ ABI, once, on
// tensors), weight externalization (package.h), then per target mlir/
// (bufferize, loops, LLVM dialect) and codegen/ (LLVM IR, opt, llc, link).
// Only per-target work belongs here: graph-level passes run once, in
// pynqo-middle-end.
//
//===----------------------------------------------------------------------===//

#include "cpu/compile.h"

#include "cpu/codegen/toolchain.h"
#include "cpu/delegate_abi/delegate_calls.h"
#include "cpu/mlir/pipeline.h"
#include "device_register.h"

#include "mlir/IR/OperationSupport.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

FailureOr<std::vector<backend::cpu::Library>>
backend::cpu::compile(ModuleOp module, WeightArena &arena, const Options &options,
                      const std::string &out, std::string &error) {
  // Every delegate call becomes func.call @__delegate__(id, in, out) on byte
  // buffers (cpu/delegate_abi/delegate_calls.cpp); the declarations go.
  if (failed(lowerDelegateCalls(module))) {
    error = "lowering the delegate calls failed";
    return failure();
  }
  // Every remaining large constant moves into the arena and is read back
  // through a new first argument `ws` (package.cpp).
  if (failed(externalizeWeights(module, arena))) {
    error = "weight externalization failed";
    return failure();
  }
  // The CPU module after these steps, large constants elided.
  if (options.keepIr) {
    std::error_code ec;
    llvm::raw_fd_ostream os(out + "/cpu.mlir", ec, llvm::sys::fs::OF_Text);
    module->print(os, OpPrintingFlags().elideLargeElementsAttrs(16).elideLargeResourceString(64));
  }

  // CPU code, once per --cpus entry: bufferize and lower to the LLVM dialect
  // (cpu/mlir/pipeline.cpp), then LLVM IR, opt and llc for the target, and
  // link model.so (cpu/codegen/toolchain.cpp). __delegate__ stays undefined;
  // the runtime's dispatcher provides it.
  std::vector<Library> libraries;
  for (const std::string &name : options.cpus) {
    auto target = cpuTarget(name, error);
    if (failed(target))
      return failure();
    // Each target needs its own copy: lowering rewrites the module in place,
    // and index widths differ per target.
    // All libraries still share one weights.bin, with the same offsets.
    OwningOpRef<ModuleOp> copy = module.clone();
    std::string dir = out + "/" + target->model;
    if (failed(lowerToLlvm(*copy, *target, dir, options.profileKernels, error)) ||
        failed(codegen(*copy, *target, dir, options.llvmBin, options.keepIr, error)))
      return failure();
    libraries.push_back({target->model, target->model + "/model.so"});
  }
  return libraries;
}
