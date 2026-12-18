#!/bin/bash
# Shared settings for the code-coverage skill. Source this; do not run it.
# Override any of these by exporting them before calling the numbered scripts.

: "${ROCM_PATH:=/opt/rocm}"                 # real ROCm install (compilers, HIP runtime, llvm-cov)
: "${WORK:=$HOME/ovx_cov}"                  # everything is created under here
: "${MIVX_SRC:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # this repo's root
: "${CTS_SRC:=$WORK/cts}"                   # Khronos CTS, branch release/openvx-1.3.2 (see SKILL.md)
: "${GPU_ARCH:=}"                           # REQUIRED for the HIP build, e.g. gfx1100 (see: rocminfo | grep gfx)
: "${HIP_DEV:=0}"                           # HIP device index of the GPU under test
: "${JOBS:=$(nproc)}"

REAL_ROCM="$ROCM_PATH"                     # keep a copy: 03_run_ctest.sh temporarily repoints ROCM_PATH at $INSTALL
INSTALL="$WORK/install"                    # instrumented MIVisionX install (libopenvx.so, libvxu.so, runvx)
PROFRAW="$WORK/profraw"
LOGS="$WORK/logs"
COV="$WORK/coverage"

# llvm-profdata/llvm-cov MUST come from the same LLVM as the amdclang that instrumented the libraries
LLVM_BIN="$(dirname "$(readlink -f "$ROCM_PATH/bin/amdclang")")"
[ -x "$LLVM_BIN/llvm-cov" ] || LLVM_BIN="$(ls -d "$ROCM_PATH"/core-*/lib/llvm/bin 2>/dev/null | tail -1)"

# Runtime environment for anything that loads the instrumented libraries
export LD_LIBRARY_PATH="$INSTALL/lib:$ROCM_PATH/lib:${CTS_SRC}/build/lib:${LD_LIBRARY_PATH:-}"
export VX_TEST_DATA_PATH="$CTS_SRC/test_data/"
export HIP_VISIBLE_DEVICES="$HIP_DEV"
export AGO_LOG_STDERR=1
