# Copyright (c) 2015 - 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

cmake_minimum_required(VERSION 3.10)

if(DEFINED ENV{ROCM_PATH})
  set(ROCM_PATH $ENV{ROCM_PATH} CACHE PATH "Default ROCm installation path")
elseif(ROCM_PATH)
  message("-- INFO:ROCM_PATH Set -- ${ROCM_PATH}")
else()
  set(ROCM_PATH /opt/rocm CACHE PATH "Default ROCm installation path")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED On)
set(CMAKE_CXX_EXTENSIONS ON)
if(NOT DEFINED CMAKE_CXX_COMPILER AND EXISTS "${ROCM_PATH}/lib/llvm/bin/amdclang++")
    set(CMAKE_C_COMPILER ${ROCM_PATH}/lib/llvm/bin/amdclang)
    set(CMAKE_CXX_COMPILER ${ROCM_PATH}/lib/llvm/bin/amdclang++)
endif()

project (openvx_coverage_extended)

include_directories (${ROCM_PATH}/include/mivisionx)
link_directories    (${ROCM_PATH}/lib)

file(GLOB COVERAGE_EXTENDED_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
add_executable(openvx_coverage_extended ${COVERAGE_EXTENDED_SOURCES})
target_link_libraries(${PROJECT_NAME} openvx vxu)

# HIP device-memory tests (images/tensors from HIP handles) are compiled when the installed OpenVX library was built
# with the HIP backend (ENABLE_HIP in its openvx_backend.h) and the HIP runtime is available; an SDK installed next to
# a CPU-only or OpenCL MIVisionX does not enable them
set(CE_OPENVX_HIP OFF)
if(EXISTS "${ROCM_PATH}/include/mivisionx/openvx_backend.h")
    file(STRINGS "${ROCM_PATH}/include/mivisionx/openvx_backend.h" CE_BACKEND_HIP_LINE REGEX "^#define[ \t]+ENABLE_HIP[ \t]+1")
    if(CE_BACKEND_HIP_LINE)
        set(CE_OPENVX_HIP ON)
    endif()
endif()
find_path(CE_HIP_INCLUDE hip/hip_runtime_api.h PATHS ${ROCM_PATH}/include /opt/rocm/include NO_DEFAULT_PATH)
find_library(CE_HIP_LIBRARY amdhip64 PATHS ${ROCM_PATH}/lib /opt/rocm/lib NO_DEFAULT_PATH)
if(NOT CE_OPENVX_HIP)
    message("-- ${PROJECT_NAME}: OpenVX is not built with the HIP backend - HIP device-memory tests disabled")
elseif(CE_HIP_INCLUDE AND CE_HIP_LIBRARY)
    target_compile_definitions(${PROJECT_NAME} PRIVATE CE_HAVE_HIP=1 __HIP_PLATFORM_AMD__)
    target_include_directories(${PROJECT_NAME} PRIVATE ${CE_HIP_INCLUDE})
    target_link_libraries(${PROJECT_NAME} ${CE_HIP_LIBRARY})
    message("-- ${PROJECT_NAME}: HIP device-memory tests enabled (${CE_HIP_INCLUDE})")
endif()
