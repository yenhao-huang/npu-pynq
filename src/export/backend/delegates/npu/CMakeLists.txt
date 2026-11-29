# The npu delegate's codegen library (LLVM 22 / MLIR), added with
# add_subdirectory() by pynqo-backend once it has found MLIR:
#
#   NpuCodegen  spec/ (layout, ISA words, Pack: B tiles) and package/
#               (programs.*), plain C++ called on the claimed linalg.matmul;
#               linked by pynqo-backend only. compile.cpp (the Delegate) is
#               compiled into pynqo-backend itself.
#
# The claim rule, allow_op.h, is header-only and upstream MLIR only:
# pynqo-middle-end includes it and never adds this folder. Includes inside
# this folder are relative to the including file, so the same names in
# ../risc_v_npu (spec/layout.h, ...) never collide.

add_library(NpuCodegen STATIC
  spec/layout.cpp
  spec/isa.cpp
  spec/pack.cpp
  package/programs.cpp)
llvm_update_compile_flags(NpuCodegen)
target_link_libraries(NpuCodegen PUBLIC MLIR)
