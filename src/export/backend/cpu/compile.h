//===- compile.h - the CPU graph to model.so per target ----------*- C++ -*-===//
//
// The CPU path of pynqo-backend, run after every delegate compiled its device
// module (the delegates take the constants they read first, in their own
// layouts). It is not a Delegate: the CPU graph calls the delegates, and it
// produces one library per --cpus entry.
//
//===----------------------------------------------------------------------===//
#ifndef BACKEND_CPU_COMPILE_H
#define BACKEND_CPU_COMPILE_H

#include "package.h"

#include "mlir/IR/BuiltinOps.h"

#include <string>
#include <vector>

namespace backend::cpu {

struct Options {
  std::vector<std::string> cpus;  // --cpus: arm-cortex-a9, native
  std::string llvmBin;            // opt, llc, clang, ld.lld
  bool keepIr = false;
  bool profileKernels = false;
};

struct Library {
  std::string model;  // the CPU model, as compile.json names it
  std::string path;   // relative to the package: <model>/model.so
};

// Compile the CPU graph in `module` (in place) into `out`:
//   - every delegate call becomes func.call @__delegate__(id, in, out) on
//     byte buffers (delegate_abi/), and the declarations go;
//   - every remaining large constant moves into `arena`, read back through a
//     new first argument `ws` (package.h); with keepIr, `out`/cpu.mlir;
//   - per --cpus entry, on its own copy: bufferize and lower to the LLVM
//     dialect (mlir/), then LLVM IR, opt, llc and link (codegen/) into
//     `out`/<model>/model.so.
// The caller writes the arena (weights.bin) and compile.json.
mlir::FailureOr<std::vector<Library>> compile(mlir::ModuleOp module, WeightArena &arena,
                                              const Options &options,
                                              const std::string &out, std::string &error);

} // namespace backend::cpu

#endif // BACKEND_CPU_COMPILE_H
