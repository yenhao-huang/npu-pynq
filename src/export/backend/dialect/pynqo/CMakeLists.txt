# The pynqo dialect (PynqoOps.td, ODS): pynqo.gemm, one matrix-core job.
# Added by pynqo-backend with add_subdirectory(); the library PynqoDialect is
# linked by pynqo-backend only (the delegates include its header and get its
# generated .inc files through PynqoOpsIncGen, but do not link it, so their
# codegen libraries keep linking MLIR alone). pynqo-middle-end never adds
# this folder.
set(LLVM_TARGET_DEFINITIONS PynqoOps.td)
mlir_tablegen(PynqoOps.h.inc -gen-op-decls)
mlir_tablegen(PynqoOps.cpp.inc -gen-op-defs)
mlir_tablegen(PynqoDialect.h.inc -gen-dialect-decls -dialect=pynqo)
mlir_tablegen(PynqoDialect.cpp.inc -gen-dialect-defs -dialect=pynqo)
add_public_tablegen_target(PynqoOpsIncGen)

add_library(PynqoDialect STATIC PynqoDialect.cpp)
add_dependencies(PynqoDialect PynqoOpsIncGen)
target_include_directories(PynqoDialect PUBLIC ${CMAKE_CURRENT_BINARY_DIR})
llvm_update_compile_flags(PynqoDialect)
target_link_libraries(PynqoDialect PUBLIC MLIR)
