#!/bin/bash
# Step 3b: build tests/openvx_api_tests/coverage_extended against the INSTRUMENTED install and run ALL of its sections
# (including kernel_fuzz, which ctest does not run because it takes long) once per AGO target.
# The program forks worker processes (kernel_fuzz, unaligned), so profiles MUST use %m (online merge):
# with %p every forked child would overwrite its parent's file and most of the coverage would be lost.
set -uo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$LOGS/coverage_extended"
B="$WORK/ce_build"
export CC="$REAL_ROCM/bin/amdclang" CXX="$REAL_ROCM/bin/amdclang++"
export ROCM_PATH="$INSTALL"   # FindMIVISIONX.cmake reads the ROCM_PATH environment variable
export LDFLAGS="-Wl,--no-as-needed -L$REAL_ROCM/lib -lamdhip64 -Wl,--as-needed -Wl,-rpath-link,$REAL_ROCM/lib"
cmake -S "$MIVX_SRC/tests/openvx_api_tests/coverage_extended" -B "$B" -DCMAKE_BUILD_TYPE=Debug > "$LOGS/coverage_extended/cfg.log" 2>&1 \
  || { echo "configure failed: $LOGS/coverage_extended/cfg.log"; exit 1; }
cmake --build "$B" -j "$JOBS" > "$LOGS/coverage_extended/build.log" 2>&1 \
  || { echo "build failed: $LOGS/coverage_extended/build.log"; exit 1; }
ulimit -c 0    # the fuzzer provokes crashes in child processes; skip core dumps
failed=""
for t in CPU GPU; do
  rm -rf "$PROFRAW/CE_$t"; mkdir -p "$PROFRAW/CE_$t"
  start=$(date +%s)
  AGO_DEFAULT_TARGET=$t LLVM_PROFILE_FILE="$PROFRAW/CE_$t/ce_%m.profraw" \
    timeout -k 30 7200 "$B/openvx_coverage_extended" > "$LOGS/coverage_extended/run_$t.log" 2>&1
  rc=$?
  echo "coverage_extended $t rc=$rc ($(( $(date +%s) - start )) s): $(grep -E '^(PASSED|FAILED):' "$LOGS/coverage_extended/run_$t.log")"
  grep -E '^(PASS|FAIL) section' "$LOGS/coverage_extended/run_$t.log"
  [ "$rc" -eq 0 ] || failed="$failed $t"
done
if [ -n "$failed" ]; then echo "03b_run_coverage_extended: FAILED on:$failed (see $LOGS/coverage_extended); the profiles were still written"; exit 1; fi
