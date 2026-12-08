cmake_minimum_required(VERSION 3.18)
project(omni_inference_engine VERSION 0.2.0 LANGUAGES CXX)

option(OMNI_ENABLE_CUDA "Build the optional CUDA backend" OFF)
option(OMNI_BUILD_BENCHMARK "Build the deterministic benchmark" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(omni_core src/maxplus.cpp)
target_include_directories(omni_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(omni_core PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow>
)

add_executable(omni_tests tests/test_maxplus.cpp)
target_link_libraries(omni_tests PRIVATE omni_core)

enable_testing()
add_test(NAME omni_tests COMMAND omni_tests)

if(OMNI_BUILD_BENCHMARK)
  add_executable(omni_bench bench/bench_maxplus.cpp)
  target_link_libraries(omni_bench PRIVATE omni_core)
endif()

if(OMNI_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(omni_cuda cuda/maxplus.cu)
  target_include_directories(omni_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(omni_cuda PUBLIC CUDA::cudart)
  set_target_properties(omni_cuda PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "61"
    POSITION_INDEPENDENT_CODE ON
  )
  target_compile_options(omni_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  add_executable(omni_cuda_tests tests/test_cuda.cpp)
  target_link_libraries(omni_cuda_tests PRIVATE omni_core omni_cuda)
  add_test(NAME omni_cuda_tests COMMAND omni_cuda_tests)
endif()
