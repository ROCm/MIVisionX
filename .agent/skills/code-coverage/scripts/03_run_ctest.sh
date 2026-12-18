#!/bin/bash
# Step 3: run MIVisionX's own ctest suite (tests/CMakeLists.txt, 69 tests) against the INSTRUMENTED install,
# once per AGO target, each pass writing its own profiles.
set -uo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$LOGS/ctest"

# ctest's find module (cmake/FindMIVISIONX.cmake) honours the ROCM_PATH *environment variable*:
# pointing it at our install makes the tests use OUR libopenvx/libvxu/runvx and not a packaged
# MIVisionX that may exist under $ROCM_PATH (e.g. /opt/rocm/core-*/share/mivisionx).
export ROCM_PATH="$INSTALL"
export CC="$REAL_ROCM/bin/amdclang" CXX="$REAL_ROCM/bin/amdclang++"
# The 17 API tests build themselves via `ctest --build-and-test` and get no cmake -D options, so pass flags by env:
#  * HIP runtime: libopenvx.so has unresolved HIP symbols -> keep libamdhip64 NEEDED (--no-as-needed)
#  * CPATH: the install has no HIP headers, vx_rpp_roi_frames.cpp needs hip/hip_runtime_api.h
export LDFLAGS="-Wl,--no-as-needed -L$REAL_ROCM/lib -lamdhip64 -Wl,--as-needed -Wl,-rpath-link,$REAL_ROCM/lib"
export CPATH="$REAL_ROCM/include"
export LD_LIBRARY_PATH="$INSTALL/lib:$REAL_ROCM/lib"

# Extra ctest arguments, e.g. CTEST_ARGS="-E openvx_coverage_extended" reproduces the 67-test suite of develop before
# coverage_extended was added (the 82.31% CTS + ctest baseline).
read -r -a CTEST_EXTRA <<< "${CTEST_ARGS:-}"

rm -rf "$WORK/ctest_build" && mkdir -p "$WORK/ctest_build" && cd "$WORK/ctest_build"
cmake -S "$MIVX_SRC/tests" -B . -DBUILT_WITH_SOURCE=OFF -DCMAKE_BUILD_TYPE=Debug > cfg.log 2>&1 \
  || { echo "configure failed: $WORK/ctest_build/cfg.log"; exit 1; }
grep -E "MIVISIONX_BACKEND" cfg.log          # expect: HIP
ctest -N ${CTEST_EXTRA[@]+"${CTEST_EXTRA[@]}"} | tail -1   # expect: Total Tests: 69 (67 with CTEST_ARGS="-E openvx_coverage_extended")

failed=""
for t in CPU GPU; do
  rm -rf "$PROFRAW/CTEST_$t"; mkdir -p "$PROFRAW/CTEST_$t"
  # %p_%m: one file per process; forked children (openvx_coverage_extended) merge into their parent's file
  AGO_DEFAULT_TARGET=$t LLVM_PROFILE_FILE="$PROFRAW/CTEST_$t/ct_%p_%m.profraw" \
    timeout -k 30 5400 ctest --timeout 900 --output-on-failure -j1 ${CTEST_EXTRA[@]+"${CTEST_EXTRA[@]}"} > "$LOGS/ctest/ctest_$t.log" 2>&1
  rc=$?
  echo "ctest $t rc=$rc: $(grep -E 'tests passed' "$LOGS/ctest/ctest_$t.log")"
  [ "$rc" -eq 0 ] || failed="$failed $t"
done
if [ -n "$failed" ]; then echo "03_run_ctest: FAILED on:$failed (see $LOGS/ctest); the profiles were still written"; exit 1; fi
