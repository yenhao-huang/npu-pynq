//===- layout.h - tiled-GEMM layout -----------------------------*- C++ -*-===//
//
// C++ port of the tiled-GEMM layout (src/vendors/npu_pynq/spec/layout.py):
// the hardware limits and where every A, B and C tile sits. The two must
// agree; the tests check that.
//
//===----------------------------------------------------------------------===//
#ifndef BACKEND_DELEGATES_NPU_SPEC_LAYOUT_H
#define BACKEND_DELEGATES_NPU_SPEC_LAYOUT_H

#include <cstdint>

namespace mlir::npu {

struct Limits {
  int64_t rows = 16, columns = 16, maxK = 256;
};

struct GemmPlan {
  int64_t m, n, k, tm, tn, tk;
  static GemmPlan make(int64_t m, int64_t n, int64_t k, const Limits &limits,
                       int64_t tk);
  int64_t mt() const { return (m + tm - 1) / tm; }
  int64_t nt() const { return (n + tn - 1) / tn; }
  int64_t kt() const { return (k + tk - 1) / tk; }
  int64_t mI(int64_t mi) const;
  int64_t nI(int64_t ni) const;
  int64_t kC(int64_t kc) const;
  int64_t aOffset(int64_t mi, int64_t kc) const;
  int64_t aBytes() const;
  int64_t bTileStride(int64_t kc) const;
  int64_t bPanel() const;
  int64_t bOffset(int64_t kc, int64_t ni) const;
  int64_t bBytes() const;
  int64_t cTileStride(int64_t mi) const;
  int64_t cPlaneBytes() const;
  int64_t cOffset(int64_t kc, int64_t mi, int64_t ni) const;
  int64_t cBytes() const;
  int64_t jobs() const { return mt() * nt() * kt(); }
};

int64_t align(int64_t value, int64_t to = 8);

} // namespace mlir::npu

#endif // BACKEND_DELEGATES_NPU_SPEC_LAYOUT_H
