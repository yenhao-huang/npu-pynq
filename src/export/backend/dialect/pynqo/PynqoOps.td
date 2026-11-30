//===- PynqoOps.td - the pynqo dialect ---------------------*- tablegen -*-===//
//
// One op, pynqo.gemm: a single job of a matrix core (the npu_pynq array, fed
// by the ISA front end or by the CVA6 scalar core). It is what a delegate's
// tiled linalg.matmul becomes once the tile's operands are placed in the
// device's packed data layout, which a memref cannot describe (packed B
// panels, one C plane per K chunk, 8-byte aligned, partial tiles not
// padded). Device-agnostic: each delegate lowers it its own way
// (risc_v_npu: MMIO stores, convert-pynqo-to-llvm).
//
//===----------------------------------------------------------------------===//
#ifndef PYNQO_OPS_TD
#define PYNQO_OPS_TD

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Pynqo_Dialect : Dialect {
  let name = "pynqo";
  let summary = "Jobs of the pynqo matrix core";
  let cppNamespace = "::mlir::pynqo";
}

class Pynqo_Op<string mnemonic, list<Trait> traits = []>
    : Op<Pynqo_Dialect, mnemonic, traits>;

def Pynqo_GemmOp : Pynqo_Op<"gemm", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "one matrix-core job: C[m, n] = A[m, k] x B[k, n]";
  let description = [{
    Issues one job of the matrix core: the INT8 tile A (`m` x `k`, row-major)
    at byte offset `a`, the INT8 tile B (`k` x `n`, row-major) at `b`, and the
    INT32 result tile C (`m` x `n`, row-major, written, not accumulated) at
    `c`. Offsets are bytes from the start of the device's data block
    (DATA_BASE); placing them is the job of the rewrite that creates the op.
    `max_m`, `max_n` and `max_k` are the array's limits (rows, columns,
    MAX_K): a constant shape must be positive and within them.

    The op reads and writes memory, so it is never removed as dead.

    ```mlir
    pynqo.gemm %m, %n, %k, %a, %b, %c {max_m = 16 : i64, max_n = 16 : i64, max_k = 256 : i64}
    ```
  }];
  let arguments = (ins Index:$m, Index:$n, Index:$k, Index:$a, Index:$b, Index:$c,
                       I64Attr:$max_m, I64Attr:$max_n, I64Attr:$max_k);
  let assemblyFormat = "$m `,` $n `,` $k `,` $a `,` $b `,` $c attr-dict";
  let hasVerifier = 1;
}

#endif // PYNQO_OPS_TD
