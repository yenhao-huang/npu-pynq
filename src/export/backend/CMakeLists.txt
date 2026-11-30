# pynqo-backend: the back end, built out of tree against an installed LLVM 22
# with MLIR. pynqo_backend.cpp is the driver; cpu/compile.cpp and each
# delegate's compile.cpp are compiled in, and it links each device's codegen
# library (delegates/npu, delegates/risc_v_npu); src/export/pipeline.py builds it when
# stale. The risc_v_npu delegate compiles RV32IMC in process and needs LLVM's
# RISCV target; without it the back end still builds, and
# --devices cpu,risc_v_npu reports the missing target.
#
#   cmake -S src/export/backend -B build/pynqo-backend -G Ninja \
#         -DMLIR_DIR=/usr/lib/llvm-22/lib/cmake/mlir
#   cmake --build build/pynqo-backend -j 1
cmake_minimum_required(VERSION 3.20)
project(pynqo-backend LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MLIR REQUIRED CONFIG)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
add_definitions(${LLVM_DEFINITIONS})

# The pynqo dialect (dialect/pynqo, ODS) before the delegates that use it.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/dialect/pynqo
                 ${CMAKE_CURRENT_BINARY_DIR}/dialect/pynqo)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/delegates/npu
                 ${CMAKE_CURRENT_BINARY_DIR}/delegates/npu)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/delegates/risc_v_npu
                 ${CMAKE_CURRENT_BINARY_DIR}/delegates/risc_v_npu)

add_executable(pynqo-backend
  pynqo_backend.cpp
  device_register.cpp
  package.cpp
  cpu/compile.cpp
  cpu/delegate_abi/delegate_calls.cpp
  cpu/mlir/interchange.cpp
  cpu/mlir/pipeline.cpp
  cpu/codegen/vectorize_hints.cpp
  cpu/codegen/toolchain.cpp
  cpu/profiling/kernel_probes.cpp
  delegates/npu/compile.cpp
  delegates/risc_v_npu/compile.cpp
  delegates/risc_v_npu/codegen/rv_codegen.cpp)
llvm_update_compile_flags(pynqo-backend)
target_include_directories(pynqo-backend PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(pynqo-backend PRIVATE NpuCodegen RvNpuCodegen PynqoDialect MLIR LLVM)

# LLVM's RISCV target is part of the LLVM shared library when it was built
# (the apt.llvm.org packages build every target).
if("RISCV" IN_LIST LLVM_TARGETS_TO_BUILD)
  target_compile_definitions(pynqo-backend PRIVATE PYNQO_HAVE_RISCV)
  message(STATUS "pynqo-backend: risc_v_npu delegate enabled (LLVM RISCV target found)")
else()
  message(WARNING "pynqo-backend: LLVM was built without the RISCV target; "
                  "the risc_v_npu delegate is disabled")
endif()
