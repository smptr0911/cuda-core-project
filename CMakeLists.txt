cmake_minimum_required(VERSION 3.24)

project(CudaCore VERSION 0.0.1 LANGUAGES CXX)

option(CUDACORE_ENABLE_CUDA "Build the CUDA runtime implementation and examples" ON)
option(CUDACORE_BUILD_TESTS "Build CudaCore tests" ON)
option(CUDACORE_BUILD_EXAMPLES "Build CudaCore examples" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CUDACORE_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 61 CACHE STRING "CUDA architectures to compile for")
    endif()

    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR
            "CUDACORE_ENABLE_CUDA=ON, but no CUDA compiler was found. "
            "Install a supported CUDA Toolkit or configure with -DCUDACORE_ENABLE_CUDA=OFF.")
    endif()

    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
endif()

set(CUDACORE_SOURCES src/device.cpp)
if(CUDACORE_ENABLE_CUDA)
    list(APPEND CUDACORE_SOURCES src/device.cu)
endif()

add_library(cudacore ${CUDACORE_SOURCES})
add_library(CudaCore::CudaCore ALIAS cudacore)
target_include_directories(cudacore PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_compile_features(cudacore PUBLIC cxx_std_17)

if(CUDACORE_ENABLE_CUDA)
    target_compile_definitions(cudacore PRIVATE CUDACORE_ENABLE_CUDA_IMPLEMENTATION=1)
    target_link_libraries(cudacore PUBLIC CUDA::cudart)
    set_target_properties(cudacore PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
endif()

if(CUDACORE_BUILD_EXAMPLES AND CUDACORE_ENABLE_CUDA)
    add_executable(hello_cuda examples/hello_cuda.cu)
    target_link_libraries(hello_cuda PRIVATE CUDA::cudart)
    set_target_properties(hello_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
endif()

if(CUDACORE_BUILD_TESTS)
    include(CTest)
    add_executable(test_device tests/test_device.cpp)
    target_link_libraries(test_device PRIVATE CudaCore::CudaCore)
    if(CUDACORE_ENABLE_CUDA)
        target_compile_definitions(test_device PRIVATE CUDACORE_TEST_CUDA_ENABLED=1)
    endif()
    add_test(NAME cudacore.device COMMAND test_device)
endif()
