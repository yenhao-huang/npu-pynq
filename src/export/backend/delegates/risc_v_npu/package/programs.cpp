//===- programs.cpp - data blocks and rv_programs.* -----------------------===//
//
// planProgram: each task's data block. writePrograms: the risc_v_npu
// counterpart of npu_pynq's writePrograms (package/programs.cpp): the
// compiled kernels and the table librv_npu_rt reads
// (src/vendors/risc_v_npu/driver/rv_npu_rt/load.cpp).
//
// Format 5 (issue #228; format 4 had no b_source, format 3 one
// parameterized kernel and a parameter block): rv_programs.bin holds one
// kernel per GEMM shape (mlir/: subgraph, tiling, pipeline, linalg_to_pynqo,
// pynqo_to_llvm); each task names its kernel, and the table says where the
// driver stages its whole B and where that B comes from.
//
//===----------------------------------------------------------------------===//

#include "programs.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir::rvnpu;

Program mlir::rvnpu::planProgram(int64_t id, const GemmPlan &plan, int64_t weightOffset) {
  // spec/layout.py data_layout: A at 0, C and the whole B each on the next
  // 64-byte boundary.
  constexpr int64_t kBlockAlign = 64;
  constexpr int64_t aBase = 0;
  int64_t cBase = align(aBase + plan.aBytes(), kBlockAlign);
  int64_t bBase = align(cBase + plan.cBytes(), kBlockAlign);
  return {id, plan, weightOffset,
          {aBase, plan.aBytes(), cBase, plan.cBytes(), bBase, plan.bBytes()}};
}

bool mlir::rvnpu::writePrograms(const std::string &dir, const Limits &limits,
                                const std::vector<Program> &programs,
                                const std::vector<Kernel> &kernels, std::string &error) {
  // Each image zero-padded to 8 bytes (the code buffer copies whole words;
  // mem_bytes already covers the padding: .bss and the stack follow, aligned).
  std::vector<int64_t> offsets, binBytes;
  int64_t at = 0;
  for (const Kernel &k : kernels) {
    int64_t size = align(static_cast<int64_t>(k.bytes.size()), 8);
    if (k.bytes.empty() || k.memBytes < size) {
      error = "risc_v_npu: a kernel binary with mem_bytes >= bin_bytes expected";
      return false;
    }
    offsets.push_back(at);
    binBytes.push_back(size);
    at += size;
  }
  for (const Program &pr : programs)
    if (pr.kernel < 0 || pr.kernel >= static_cast<int64_t>(kernels.size())) {
      error = "risc_v_npu: a task without a kernel";
      return false;
    }

  std::error_code ec;
  {
    llvm::raw_fd_ostream bin(dir + "/rv_programs.bin", ec, llvm::sys::fs::OF_None);
    if (ec) {
      error = "cannot write rv_programs.bin: " + ec.message();
      return false;
    }
    for (size_t i = 0; i < kernels.size(); ++i) {
      bin.write(reinterpret_cast<const char *>(kernels[i].bytes.data()), kernels[i].bytes.size());
      for (int64_t pad = static_cast<int64_t>(kernels[i].bytes.size()); pad < binBytes[i]; ++pad)
        bin << '\0';
    }
  }

  // rv_programs.txt: the table librv_npu_rt reads, one record per line.
  //   rv-programs 5 <rows> <columns> <max_k> <kernel_count> <task_count>
  //   kernel <index> <offset> <bin_bytes> <mem_bytes>            (index 0, 1, ...)
  //   task <id> <kernel> <m> <n> <k> <tm> <tn> <tk> <a_bytes> <c_base> <c_bytes>
  //        <b_base> <weight_offset> <b_bytes> <b_source>        (one line; id 0, 1, ...)
  // b_source: 0 B in weights.bin, 1 B in the input buffer after A (BSource).
  // offset: the image in rv_programs.bin (the images back to back, in index
  // order); bin_bytes: its size, a multiple of 8; mem_bytes: what it uses from
  // its load address. A is at 0 of the data block (no parameter block).
  {
    llvm::raw_fd_ostream txt(dir + "/rv_programs.txt", ec, llvm::sys::fs::OF_Text);
    if (ec) {
      error = "cannot write rv_programs.txt: " + ec.message();
      return false;
    }
    txt << "rv-programs 5 " << limits.rows << " " << limits.columns << " " << limits.maxK
        << " " << kernels.size() << " " << programs.size() << "\n";
    for (size_t i = 0; i < kernels.size(); ++i)
      txt << "kernel " << i << " " << offsets[i] << " " << binBytes[i] << " "
          << kernels[i].memBytes << "\n";
    for (const Program &pr : programs)
      txt << "task " << pr.id << " " << pr.kernel << " " << pr.plan.m << " " << pr.plan.n
          << " " << pr.plan.k << " " << pr.plan.tm << " " << pr.plan.tn << " " << pr.plan.tk
          << " " << pr.data.aBytes << " " << pr.data.cBase << " " << pr.data.cBytes << " "
          << pr.data.bBase << " " << pr.weightOffset << " " << pr.data.bBytes << " "
          << static_cast<int>(pr.bSource) << "\n";
  }

  llvm::raw_fd_ostream js(dir + "/rv_programs.json", ec, llvm::sys::fs::OF_Text);
  if (ec) {
    error = "cannot write rv_programs.json: " + ec.message();
    return false;
  }
  // The plan each kernel was compiled for: that of its first task.
  std::vector<const Program *> first(kernels.size(), nullptr);
  for (const Program &pr : programs)
    if (!first[pr.kernel])
      first[pr.kernel] = &pr;
  llvm::json::OStream j(js, 1);
  j.object([&] {
    j.attribute("format", "rv-programs/5");
    j.attribute("march", "rv32imc");
    j.attribute("mabi", "ilp32");
    j.attribute("rows", limits.rows);
    j.attribute("columns", limits.columns);
    j.attribute("max_k", limits.maxK);
    j.attributeArray("kernels", [&] {
      for (size_t i = 0; i < kernels.size(); ++i)
        j.object([&] {
          j.attribute("index", static_cast<int64_t>(i));
          j.attribute("offset", offsets[i]);
          j.attribute("bin_bytes", binBytes[i]);
          j.attribute("mem_bytes", kernels[i].memBytes);
          if (const Program *pr = first[i]) {
            j.attribute("m", pr->plan.m);
            j.attribute("n", pr->plan.n);
            j.attribute("k", pr->plan.k);
            j.attribute("tm", pr->plan.tm);
            j.attribute("tn", pr->plan.tn);
            j.attribute("tk", pr->plan.tk);
          }
        });
    });
    j.attributeArray("tasks", [&] {
      for (const Program &pr : programs)
        j.object([&] {
          j.attribute("id", pr.id);
          j.attribute("kernel", pr.kernel);
          j.attribute("m", pr.plan.m);
          j.attribute("n", pr.plan.n);
          j.attribute("k", pr.plan.k);
          j.attribute("tm", pr.plan.tm);
          j.attribute("tn", pr.plan.tn);
          j.attribute("tk", pr.plan.tk);
          j.attribute("jobs", pr.plan.jobs());
          j.attribute("b_source", pr.bSource == BSource::Input ? "input" : "weights");
          j.attribute("weight_offset", pr.weightOffset);
          j.attribute("a_base", pr.data.aBase);
          j.attribute("a_bytes", pr.data.aBytes);
          j.attribute("c_base", pr.data.cBase);
          j.attribute("c_bytes", pr.data.cBytes);
          j.attribute("b_base", pr.data.bBase);
          j.attribute("b_bytes", pr.data.bBytes);
        });
    });
  });
  return true;
}
