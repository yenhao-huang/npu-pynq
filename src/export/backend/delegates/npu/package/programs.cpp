//===- programs.cpp - NPU contractions as ISA programs --------------------===//
//
// One program per claimed matmul (its delegate id) over its whole B: libnpu_rt
// stages the task's B block once per call and runs the program once (no
// segments, issue #219). ADDR_B words hold offsets inside that block; the
// loader relocates them to wherever the block sits in DDR.
//
//===----------------------------------------------------------------------===//

#include "programs.h"

#include "../spec/isa.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir::npu;

Program mlir::npu::encode(int64_t id, const GemmPlan &plan, int64_t weightOffset,
                          std::vector<uint64_t> &words) {
  Program program{id, plan, weightOffset, static_cast<int64_t>(words.size()), 0, {},
                  BSource::Weights};
  int64_t cBase = align(plan.aBytes(), 64);
  std::vector<int64_t> bWords;
  encodeGemm(plan, 0, 0, cBase, words, bWords);
  words.push_back(encodeEnd());
  program.length = static_cast<int64_t>(words.size()) - program.wordOffset;
  for (int64_t w : bWords)
    program.relocations.push_back(w - program.wordOffset);
  return program;
}

bool mlir::npu::writePrograms(const std::string &dir, const Limits &limits,
                              const std::vector<uint64_t> &words,
                              const std::vector<Program> &programs,
                              std::string &error) {
  std::error_code ec;
  {
    llvm::raw_fd_ostream bin(dir + "/programs.bin", ec, llvm::sys::fs::OF_None);
    if (ec) {
      error = "cannot write programs.bin: " + ec.message();
      return false;
    }
    for (uint64_t w : words)
      for (int byte = 0; byte < 8; ++byte)
        bin << static_cast<char>((w >> (8 * byte)) & 0xff);
  }

  // programs.txt: the table libnpu_rt reads, one record per line.
  // Format 3 (issue #228; format 2 had no b_source, format 1 per-segment
  // `seg` lines):
  //   npu-programs 3 <rows> <columns> <max_k> <words> <count>
  //   task <id> <m> <n> <k> <tm> <tn> <tk> <a_bytes> <c_base> <c_bytes>
  //        <word_offset> <length> <weight_offset> <b_bytes> <b_source> <nrel> <rel>...
  // (one line per task). b_bytes is the whole B (nt * b_panel); b_source is
  // 0 (B in weights.bin) or 1 (B in the input buffer after A, BSource); each
  // rel is an ADDR_B word index relative to word_offset.
  {
    llvm::raw_fd_ostream txt(dir + "/programs.txt", ec, llvm::sys::fs::OF_Text);
    if (ec) {
      error = "cannot write programs.txt: " + ec.message();
      return false;
    }
    txt << "npu-programs 3 " << limits.rows << " " << limits.columns << " "
        << limits.maxK << " " << words.size() << " " << programs.size() << "\n";
    for (const Program &p : programs) {
      txt << "task " << p.id << " " << p.plan.m << " " << p.plan.n << " "
          << p.plan.k << " " << p.plan.tm << " " << p.plan.tn << " "
          << p.plan.tk << " " << p.plan.aBytes() << " "
          << align(p.plan.aBytes(), 64) << " " << p.plan.cBytes() << " "
          << p.wordOffset << " " << p.length << " " << p.weightOffset << " "
          << p.plan.bBytes() << " " << static_cast<int>(p.bSource) << " "
          << p.relocations.size();
      for (int64_t r : p.relocations)
        txt << " " << r;
      txt << "\n";
    }
  }

  llvm::raw_fd_ostream js(dir + "/programs.json", ec, llvm::sys::fs::OF_Text);
  if (ec) {
    error = "cannot write programs.json: " + ec.message();
    return false;
  }
  llvm::json::OStream j(js, 1);
  j.object([&] {
    j.attribute("format", "npu-programs/3");
    j.attribute("isa_version", 1);
    j.attribute("rows", limits.rows);
    j.attribute("columns", limits.columns);
    j.attribute("max_k", limits.maxK);
    j.attribute("words", static_cast<int64_t>(words.size()));
    j.attributeArray("tasks", [&] {
      for (const Program &p : programs)
        j.object([&] {
          j.attribute("id", p.id);
          j.attribute("m", p.plan.m);
          j.attribute("n", p.plan.n);
          j.attribute("k", p.plan.k);
          j.attribute("tk", p.plan.tk);
          j.attribute("jobs", p.plan.jobs());
          j.attribute("b_source", p.bSource == BSource::Input ? "input" : "weights");
          j.attribute("weight_offset", p.weightOffset);
          j.attribute("word_offset", p.wordOffset);
          j.attribute("length", p.length);
          j.attribute("b_bytes", p.plan.bBytes());
        });
    });
  });
  return true;
}
