#!/bin/bash
# Step 1: build + install MIVisionX (HIP, Debug, LLVM coverage) and build the CTS against it.
set -euo pipefail
source "$(dirname "$0")/env.sh"
[ -n "$GPU_ARCH" ] || { echo "Set GPU_ARCH (e.g. export GPU_ARCH=gfx1100)"; exit 1; }
[ -f "$CTS_SRC/CMakeLists.txt" ] || { echo "CTS not found at $CTS_SRC - run 00_get_cts.sh first"; exit 1; }
# Only the private GitLab CTS has the ReqTags tests (and the OPENVX_CONFORMANCE_REQ_TAGS option).
REQ_FLAG=()
if grep -q "OPENVX_CONFORMANCE_REQ_TAGS" "$CTS_SRC/CMakeLists.txt"; then REQ_FLAG=(-DOPENVX_CONFORMANCE_REQ_TAGS=ON)
else echo "NOTE: this CTS has no requirement-tag tests (public GitHub branch); building WITHOUT ReqTags"; fi
mkdir -p "$LOGS"

echo "== MIVisionX: HIP, Debug, CODE_COVERAGE=ON, GPU_TARGETS=$GPU_ARCH"
command -v python3 >/dev/null || { echo "python3 is required (ctest silently drops its Python tests without it)"; exit 1; }
echo "NOTE: this deletes and recreates $MIVX_SRC/build and $CTS_SRC/build"
rm -rf "$MIVX_SRC/build" && mkdir "$MIVX_SRC/build" && cd "$MIVX_SRC/build"
cmake .. -DBACKEND=HIP -DGPU_TARGETS="$GPU_ARCH" -DCODE_COVERAGE=ON -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_C_COMPILER="$ROCM_PATH/bin/amdclang" -DCMAKE_CXX_COMPILER="$ROCM_PATH/bin/amdclang++" \
  -DCMAKE_INSTALL_PREFIX="$INSTALL" > "$LOGS/cmake_mivx.log" 2>&1
make -j"$JOBS" > "$LOGS/make_mivx.log" 2>&1
make install    > "$LOGS/install_mivx.log" 2>&1
ls "$INSTALL/lib/libopenvx.so" "$INSTALL/lib/libvxu.so" "$INSTALL/bin/runvx"

echo "== CTS: Vision + ReqTags + Pipelining + Streaming (use ABSOLUTE paths; an unset variable here silently becomes /lib/...)"
rm -rf "$CTS_SRC/build" && mkdir "$CTS_SRC/build" && cd "$CTS_SRC/build"
# -O2 (not the CTS default -O3): amdclang -O3 miscompiles the CTS harness (per MIVisionX CI notes).
# The HIP runtime is appended at the END of the link line: libopenvx.so has unresolved HIP symbols.
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG" -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" \
  -DCMAKE_C_COMPILER="$ROCM_PATH/bin/amdclang" -DCMAKE_CXX_COMPILER="$ROCM_PATH/bin/amdclang++" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DOPENVX_INCLUDES="$MIVX_SRC/amd_openvx/openvx/include" \
  -DOPENVX_LIBRARIES="$INSTALL/lib/libopenvx.so;$INSTALL/lib/libvxu.so;pthread;dl;m;rt" \
  -DOPENVX_CONFORMANCE_VISION=ON ${REQ_FLAG[@]+"${REQ_FLAG[@]}"} \
  -DOPENVX_USE_PIPELINING=ON -DOPENVX_USE_STREAMING=ON \
  -DCMAKE_C_STANDARD_LIBRARIES="-L$ROCM_PATH/lib -lamdhip64" \
  -DCMAKE_CXX_STANDARD_LIBRARIES="-L$ROCM_PATH/lib -lamdhip64" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$ROCM_PATH/lib" > "$LOGS/cmake_cts.log" 2>&1
grep OPENVX_LIBRARIES "$LOGS/cmake_cts.log"       # must show real paths, not /lib/libopenvx.so
make -j"$JOBS" > "$LOGS/make_cts.log" 2>&1
ls -l "$CTS_SRC/build/bin/vx_test_conformance"
echo BUILD_OK
