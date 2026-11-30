//===- compile.cpp - the risc_v_npu delegate: entry point ---------------===//
//
//   compile(ir/delegates/risc_v_npu.mlir), one @risc_v_npu_<id> function per
//   delegate id, in id order (the device's program index):
//     check         one claimable linalg.matmul, its result returned, in
//                   one of the claim rule's two forms: one argument (the
//                   activation) and a constant B, or two arguments, A and B,
//                   both known at run time; M, K, N and tk = min(K, MAX_K)
//                   are read off that matmul (the NPU runs K in chunks of
//                   tk; librv_npu_rt sums them into the M x N result)
//     Pack          the weight form's B as B tiles, into the arena; the
//                   dynamic form's B is packed by librv_npu_rt at every
//                   call, from the input buffer (A, then B), into the same
//                   layout, at the data block's bBase
//     planProgram   its data block (spec/layout.py); no segments: the
//                   driver stages the whole B and runs the task once
//     its kernel    one per GemmPlan (issue #219): tasks of the same shape
//                   share it, built once, from the first such task's matmul:
//       0-subgraph  mlir/subgraph: the static linalg.matmul as the kernel
//                   function, on placeholder operands, FENCE at exit
//       1-tiling    mlir/tiling: tileGemm with the plan's [TM, TN, TK] (static),
//                   loops m -> k -> n
//       2-bufferize mlir/pipeline: one-shot-bufferize (+ cse, canonicalize,
//                   loop-invariant-code-motion)
//       3-pynqo     convert-linalg-to-pynqo: each tiled matmul -> pynqo.gemm
//                   with its offsets in the task's data block
//       4-llvm      convert-pynqo-to-llvm (MMIO stores) with the upstream
//                   conversions to the LLVM dialect
//       then rv_codegen: RV32IMC, linked with crt0.S and link.ld, flattened
//     (--keep-ir writes <out>/risc_v_npu/kernel<i>.<n>-<stage>.mlir after each)
//   then rv_programs.bin / rv_programs.txt / rv_programs.json (format 5)
//
// Modelled on delegates/npu/compile.cpp. The device code (this folder)
// never includes the back end; this file is the only place the two meet.
//
//===----------------------------------------------------------------------===//

#include "compile.h"

#include "codegen/rv_codegen.h"
#include "codegen/runtime.h"

#include "../../package.h"

#include "allow_op.h"
#include "mlir/pipeline.h"
#include "mlir/subgraph.h"
#include "mlir/tiling.h"
#include "package/programs.h"
#include "spec/pack.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/Support/FileSystem.h"

#include <map>
#include <tuple>

using namespace mlir;

namespace backend {
namespace {

// The arena layout id for tiled weights, as the npu delegate's: the B tile
// layout is the same matrix-core layout, so the two could share the bytes.
constexpr int kLayoutBTiles = 1;
// Written by the middle end (middle-end/linalg/transforms/Passes.h).
constexpr llvm::StringLiteral kDelegateIdAttr = "pynqo.delegate_id";

// One claimed matmul, as the device runs it: lhs [m, k] @ B [k, n] ->
// [m, n], K in chunks of tk. `weight` is B in the weight form, null in the
// dynamic form.
struct Gemm {
  linalg::MatmulOp matmul;
  arith::ConstantOp weight;
  int64_t m, k, n, tk;
};

// The subgraph the device runs, returned: in the weight form
// %y = linalg.matmul(%arg0, constant), in the dynamic form
// %y = linalg.matmul(%arg0, %arg1), into a zero accumulator.
// rvnpu::isClaimableWeight / isClaimableDynamic check static 2-D INT8
// operands and a static 2-D INT32 accumulator; the shapes must also agree,
// and tk be positive.
FailureOr<Gemm> subgraph(func::FuncOp fn, int64_t maxK) {
  SmallVector<linalg::MatmulOp> matmuls;
  fn.walk([&](linalg::MatmulOp op) { matmuls.push_back(op); });
  bool weight = matmuls.size() == 1 && rvnpu::isClaimableWeight(matmuls.front());
  bool dynamic = matmuls.size() == 1 && rvnpu::isClaimableDynamic(matmuls.front());
  if (fn.isExternal() || (!weight && !dynamic) ||
      fn.getNumArguments() != (dynamic ? 2u : 1u)) {
    fn.emitError("a risc_v_npu function must hold one claimable linalg.matmul and take its "
                 "activation, or A and B for a dynamic right operand");
    return failure();
  }
  linalg::MatmulOp matmul = matmuls.front();
  Operation *ret = fn.front().getTerminator();
  if (matmul.getInputs()[0] != fn.getArgument(0) ||
      (dynamic && matmul.getInputs()[1] != fn.getArgument(1)) || ret->getNumOperands() != 1 ||
      ret->getOperand(0) != matmul->getResult(0)) {
    fn.emitError("a risc_v_npu function must return the matmul of its arguments");
    return failure();
  }
  auto lhs = cast<RankedTensorType>(matmul.getInputs()[0].getType());
  auto rhs = cast<RankedTensorType>(matmul.getInputs()[1].getType());
  auto out = cast<RankedTensorType>(matmul->getResult(0).getType());
  int64_t m = lhs.getDimSize(0), k = lhs.getDimSize(1), n = rhs.getDimSize(1);
  int64_t tk = std::min<int64_t>(k, maxK);
  if (rhs.getDimSize(0) != k || out.getDimSize(0) != m || out.getDimSize(1) != n ||
      tk <= 0) {
    matmul.emitError("a risc_v_npu matmul must be [M, K] x [K, N] -> [M, N] with K and MAX_K "
                     "positive");
    return failure();
  }
  return Gemm{matmul, matmul.getInputs()[1].getDefiningOp<arith::ConstantOp>(), m, k, n, tk};
}

// The kernel of one GEMM shape, stage by stage (see the header), from the
// claimed matmul of a task with that shape; with --keep-ir each stage's IR
// goes to <work>/<name>.<n>-<stage>.mlir.
FailureOr<OwningOpRef<ModuleOp>> buildKernel(linalg::MatmulOp source,
                                             const rvnpu::Program &program,
                                             const rvnpu::Limits &limits,
                                             const std::string &work, const std::string &name,
                                             bool keepIr) {
  OwningOpRef<ModuleOp> code = rvnpu::buildSubgraph(source);
  int stage = 0;
  auto keep = [&](llvm::StringRef what) {
    if (!keepIr)
      return;
    llvm::sys::fs::create_directories(work);
    std::error_code ec;
    llvm::raw_fd_ostream os(work + "/" + name + "." + std::to_string(stage++) + "-" +
                                what.str() + ".mlir",
                            ec, llvm::sys::fs::OF_Text);
    if (!ec)
      code->print(os);
  };
  auto fail = [&](llvm::StringRef what) {
    emitError(code->getLoc(), "risc_v_npu: kernel stage ") << what << " failed";
    return failure();
  };
  keep("subgraph");
  linalg::MatmulOp matmul;
  code->walk([&](linalg::MatmulOp op) { matmul = op; });
  const rvnpu::GemmPlan &plan = program.plan;
  Builder b(code->getContext());
  rvnpu::GemmTiling tiling{{b.getIndexAttr(plan.tm), b.getIndexAttr(plan.tn),
                            b.getIndexAttr(plan.tk)}};
  IRRewriter rewriter(code->getContext());
  if (!matmul || failed(rvnpu::tileGemm(rewriter, matmul, tiling)))
    return fail("tiling");
  keep("tiling");
  if (failed(rvnpu::bufferize(*code)))
    return fail("bufferize");
  keep("bufferize");
  rvnpu::JobLayout layout{plan, limits, program.data.aBase, program.data.cBase,
                          program.data.bBase};
  if (failed(rvnpu::toPynqo(*code, layout)))
    return fail("pynqo");
  keep("pynqo");
  if (failed(rvnpu::convertToLLVMDialect(*code)))
    return fail("llvm");
  keep("llvm");
  return std::move(code);
}

class RiscvNpuDelegate : public Delegate {
public:
  explicit RiscvNpuDelegate(const RiscvNpuOptions &options) : options(options) {}

  std::string name() const override { return "risc_v_npu"; }

  FailureOr<std::vector<int64_t>> compile(ModuleOp module, WeightArena &arena,
                                          const std::string &out) override {
    std::vector<std::pair<int64_t, func::FuncOp>> functions;
    for (auto fn : module.getOps<func::FuncOp>())
      if (auto id = fn->getAttrOfType<IntegerAttr>(kDelegateIdAttr))
        functions.push_back({id.getInt(), fn});
    llvm::sort(functions, [](const auto &a, const auto &b) { return a.first < b.first; });
    if (!functions.empty() && !rvCodegenAvailable()) {
      emitError(module.getLoc(), "risc_v_npu: pynqo-backend was built without LLVM's RISCV target");
      return failure();
    }

    rvnpu::Limits limits{options.rows, options.columns, options.maxK};
    std::vector<rvnpu::Program> programs;
    std::vector<rvnpu::Kernel> kernels;
    // One kernel per GEMM shape: the plan fixes the tiling and, through
    // planProgram, every offset the kernel builds in.
    std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>, int64_t> byShape;
    std::vector<int64_t> ids;
    std::string runtimeAsm = rvnpu::mmioEquates() + rvnpu::crt0Source().str();
    std::string work = out + "/risc_v_npu";
    for (auto [id, fn] : functions) {
      auto gemm = subgraph(fn, options.maxK);
      if (failed(gemm))
        return failure();
      // The weight form's B sits in weights.bin at `offset`; the dynamic
      // form's is packed by librv_npu_rt at every call (offset 0).
      int64_t offset = 0;
      if (gemm->weight) {
        auto data = constantBytes(gemm->weight.getValue());
        if (failed(data)) {
          gemm->matmul.emitError("risc_v_npu weight is not a dense constant");
          return failure();
        }
        // The B layout depends only on (k, n, tk): pack with m = 1 once.
        rvnpu::GemmPlan layout = rvnpu::GemmPlan::make(1, gemm->n, gemm->k, limits, gemm->tk);
        std::vector<int8_t> tiles =
            rvnpu::packB(layout, reinterpret_cast<const int8_t *>(data->data()));
        offset = arena.add(
            gemm->weight.getValue().getAsOpaquePointer(), kLayoutBTiles,
            llvm::ArrayRef<char>(reinterpret_cast<const char *>(tiles.data()), tiles.size()));
      }
      rvnpu::GemmPlan plan =
          rvnpu::GemmPlan::make(gemm->m, gemm->n, gemm->k, limits, gemm->tk);
      int64_t index = static_cast<int64_t>(programs.size());
      rvnpu::Program program = rvnpu::planProgram(index, plan, offset);
      auto key = std::make_tuple(plan.m, plan.n, plan.k, plan.tm, plan.tn, plan.tk);
      auto [found, isNew] = byShape.try_emplace(key, static_cast<int64_t>(kernels.size()));
      program.kernel = found->second;
      program.bSource = gemm->weight ? rvnpu::BSource::Weights : rvnpu::BSource::Input;
      if (isNew) {
        std::string name = "kernel" + std::to_string(program.kernel);
        auto code = buildKernel(gemm->matmul, program, limits, work, name, options.keepIr);
        if (failed(code))
          return failure();
        RvImage image;
        std::string error;
        if (failed(rvCodegen(**code, RvTarget{}, runtimeAsm, rvnpu::linkScript(), work, name,
                             options.llvmBin, options.keepIr, image, error))) {
          emitError(module.getLoc(), error);
          return failure();
        }
        kernels.push_back({std::move(image.bytes), image.memBytes});
      }
      programs.push_back(program);
      ids.push_back(id);
    }
    if (!options.keepIr)
      llvm::sys::fs::remove(work);  // only succeeds when empty
    std::string error;
    if (!rvnpu::writePrograms(out, limits, programs, kernels, error)) {
      emitError(module.getLoc(), error);
      return failure();
    }
    return ids;
  }

private:
  RiscvNpuOptions options;
};

} // namespace

std::unique_ptr<Delegate> createRiscvNpuDelegate(const RiscvNpuOptions &options) {
  return std::make_unique<RiscvNpuDelegate>(options);
}

} // namespace backend
