---
name: code-coverage
description: Measure LLVM source-based code coverage of MIVisionX libopenvx.so and libvxu.so (HIP backend) by running the Khronos OpenVX 1.3.2 CTS (Vision + requirement tags from the private Khronos GitLab, or the public GitHub CTS without requirement tags if there is no access; CPU and GPU targets), MIVisionX's own ctest suite and the coverage_extended tests, and reproduce the documented numbers (90.15% lines / 96.33% functions with everything, 82.31% for the CTS + the original 67-test ctest). Use when asked to generate, reproduce, compare or improve OpenVX code coverage, or to run full conformance with coverage on a Linux GPU machine.
---

# MIVisionX code coverage (libopenvx.so + libvxu.so)

Builds MIVisionX (HIP backend, Debug, `-DCODE_COVERAGE=ON`), runs every test suite we have on both the
`CPU` and `GPU` AGO targets, merges the `.profraw` files and reports coverage with `llvm-cov`.

## Numbers to reproduce

Measured on `develop` @ `b6943fa5` plus this skill and `tests/openvx_api_tests/coverage_extended`, Ubuntu 24.04, native ROCm
Core SDK 10.x (HIP 7.16), Radeon RX 7900 XT (`gfx1100`), objects = `libopenvx.so` + `libvxu.so` (test sources excluded).
Every row below was reproduced by running the scripts unmodified in a fresh clone and a new `WORK` directory (2026-12-17).

| Report (`$WORK/coverage/<name>`) | What ran | Lines | Functions | Regions | Branches |
|---|---|---|---|---|---|
| `cts_only` | CTS, CPU + GPU (steps 0-2) | 61.05% | 74.16% | 60.37% | 49.50% |
| `ctest_only` | ctest, 69 tests, CPU + GPU (step 3) | 85.31% | 91.92% | 82.01% | 68.31% |
| `cts_plus_ctest` | CTS + ctest | 86.98% | 93.76% | 83.98% | 70.84% |
| **`all`** | CTS + ctest + coverage_extended incl. kernel fuzzer (step 3b) | **90.15%** (53,135 / 58,939) | **96.33%** (1,312 / 1,362) | 88.03% | 76.19% |
| `cts_plus_ctest` with `CTEST_ARGS="-E openvx_coverage_extended"` | CTS + the original 67-test ctest of `develop` | **82.31%** (48,510) | 92.73% | 79.56% | 65.71% |
| `ctest_only` with the same `CTEST_ARGS` | the original 67-test ctest | 78.50% | 90.23% | 75.47% | 60.74% |

82.31% is the historical baseline (CTS + the ctest suite as it was before coverage_extended); 90.15% is the current number.
Excluding code that provably cannot run in a HIP build (`unreachable.py`, step 3b section) the `all` run is 91.94% of lines and
98.36% of functions.

Expected test results behind those numbers:

| Suite | Target | Result |
|---|---|---|
| CTS (7,644 enabled tests, 72 suites, incl. 1,687 `ReqTags.*`) | CPU, one process | 7,644 / 7,644 pass (Vision profile 6,778 / 6,778) |
| CTS | GPU, one process per suite | 7,644 / 7,644 pass, no GPU fence timeouts |
| ctest (69 tests; 67 with the `CTEST_ARGS` above) | CPU pass and GPU pass | all pass in both passes |
| coverage_extended, all sections (step 3b) | CPU / GPU | 11,097 / 12,620 checks, 0 failed |

Pinned inputs (use these to reproduce exactly):

- MIVisionX `develop` @ `b6943fa50b2ffcbe4b9c3dacbef8d7035c91b997` plus this skill and the coverage_extended tests (the PR
  that adds them). On a later `develop` that contains them, just check out that commit; the numbers will drift a little.
- CTS `origin/release/openvx-1.3.2` @ `2aea0d65754be4869be6fcce44b1c42c1c97b0e7` (2026-10-07, "Create LICENSE Apache 2.0").
- ROCm Core SDK 10.x on Ubuntu 24.04.5 (`/opt/rocm/core-10.1`, HIP 7.16.26385, `amdclang` 24.0.0git), cmake 3.28.3.

Some CTS and ctest inputs are random, so expect differences of a few lines between runs (the reference run and an earlier
one differed by 4 lines in `all` and 2 lines in the 82.31% row). Treat the table as the reference for that commit.

## Prerequisites

- Linux with ROCm **Core SDK** (HIP, `amdclang`/`amdclang++`, `llvm-cov`, `llvm-profdata`, `half`, `rpp`) and a **working GPU**
  (`/dev/kfd` present, `rocminfo` lists it, user in the `render` group). cmake >= 3.10, git, python3.
- **`python3` must be installed** (stdlib only). `tests/CMakeLists.txt` wraps the Python vision tests in `if(Python3_FOUND)`,
  so without Python the suite silently shrinks below 69 tests and coverage drops. Always check `Total Tests: 69`.
- Keep the checkout and `WORK` path free of the strings `test` and `conformance` (`04_report.sh` refuses to run otherwise;
  see "Reproducibility notes"). Prefer a native Linux filesystem (not `/mnt/c`).
- No `lcov`/`genhtml`/sudo needed: HTML comes from `llvm-cov show`.
- A **bare-metal** GPU is strongly recommended (pitfall 1).
- Find your GPU arch and HIP device index: `rocminfo | grep -E "Marketing Name|gfx"` (HIP device 0 is the first GPU agent;
  integrated GPUs can be device 1, and tests fail there if you built for a different arch).

## Step 0: get the CTS (`scripts/00_get_cts.sh`)

There are two CTS sources, and **only the first has the requirement-tag (`ReqTags`) tests**:

| Source | Branch | Access | ReqTags | Used for |
|---|---|---|---|---|
| Khronos **GitLab** `https://gitlab.khronos.org/openvx/cts.git` | `release/openvx-1.3.2` | **private** | **yes** (1,687 tests enabled) | the 82.31% baseline |
| Public **GitHub** `https://github.com/KhronosGroup/OpenVX-cts.git` | `openvx_1.3.2` | public | **no** (no `test_req_tags.c`, no `OPENVX_CONFORMANCE_REQ_TAGS` option) | fallback |

`bash scripts/00_get_cts.sh` tries GitLab first (credential prompts are disabled, so a user without access fails fast instead of
hanging) and **automatically falls back to GitHub**, printing a warning that ReqTags are missing. It records what it got in
`$CTS_SRC/.cts_source` (`source`, `url`, `branch`, `commit`, `req_tags=yes|no`). Options:

- `CTS_SOURCE=gitlab` - require GitLab; fail instead of falling back. `CTS_SOURCE=github` - go straight to GitHub.
- `CTS_GITLAB_URL=git@gitlab.khronos.org:openvx/cts.git` - use SSH (set up your key first; `BatchMode` is on, so no prompts).
- If `$CTS_SRC` already contains a CTS the script does nothing (delete the directory to re-fetch).

Tested: with no GitLab credentials the script fell back to GitHub (`0606c6e5`, 2026-10-07), `CTS_SOURCE=gitlab` failed with no
fallback, and a re-run did not re-clone.

**`git-lfs` is NOT required** (verified at GitLab `2aea0d65` and GitHub `0606c6e5`, both 2026-10-07):
neither tree has a `.gitattributes` or `.lfsconfig`; `test_data/` has 791 blobs / 57,233,309 bytes with **0** LFS pointer stubs
(118 blobs are under 300 bytes, none is a pointer); and the `test_data` git tree hash is identical on both sources
(`b2dc2631bf63abcc1ad8aeff0e1b1ff1ed4f8b63`), so the data is byte-for-byte the same. The GitLab-branch CTS ran 7,644 / 7,644 on a
machine with no `git-lfs`. The `lfs: true` in the CTS's own `.github/workflows/conformance.yml` and the `git lfs pull` in
MIVisionX's `conformance-hip.yml` are no-ops for these commits. If a future commit moves data into LFS, `00_get_cts.sh`
fails loudly (pointer-stub scan, and it runs `git lfs pull` when `git-lfs` is available) instead of producing bogus test failures.
The GitLab baseline commit is
`2aea0d65754be4869be6fcce44b1c42c1c97b0e7`; to pin it for a manual clone use `git fetch origin 2aea0d65 && git checkout 2aea0d65`.

**What changes with the GitHub fallback:** `01_build.sh` omits the `ReqTags` CMake flag automatically, the CTS has fewer tests,
and the results/coverage will **not** match the 82.31% table below (that needs GitLab). See "GitHub-fallback results".

## Steps

All scripts live in `scripts/` and read `scripts/env.sh`. Defaults: `WORK=$HOME/ovx_cov`, `ROCM_PATH=/opt/rocm`,
`CTS_SRC=$WORK/cts`, `HIP_DEV=0`. `GPU_ARCH` has no default.

```bash
export GPU_ARCH=gfx1100          # your GPU
export WORK=$HOME/ovx_cov_run1   # use a NEW dir per run (default $HOME/ovx_cov can collide with older runs)
S=.agent/skills/code-coverage/scripts

bash $S/00_get_cts.sh    # CTS from private GitLab (ReqTags) or, if no access, public GitHub (no ReqTags)
bash $S/01_build.sh      # MIVisionX (HIP, Debug, coverage) + CTS (Vision + ReqTags if present + Pipelining + Streaming)
bash $S/02_run_cts.sh    # CTS: CPU full run, then GPU one-process-per-suite
bash $S/03_run_ctest.sh  # MIVisionX ctest (69 tests) x {CPU, GPU}
bash $S/03b_run_coverage_extended.sh  # all coverage_extended sections incl. the kernel fuzzer (needed for the 90% number)
bash $S/04_report.sh     # merge + report: cts_only, ctest_only, cts_plus_ctest, all
```

Run the commands from the repository root, in this order (later steps need the instrumented install from step 1).
The long steps (02, 03) are best run detached (`nohup ... &`) with the log tailed. Wall times on the reference machine:
build 19 s, CTS 11.5 min, ctest 14 min, coverage_extended 3 min, report 3 s.
Every step exits non-zero when anything in it failed: a CTS suite with failures or without a `#REPORT` line (crashed or
timed out), a failing ctest or coverage_extended pass, a configure error, or a report that could not be produced. Steps
02-03b still write their profiles, so the report can be generated, but numbers from a failed run are not the reference ones.

What each step does and why:

1. **Build** - MIVisionX with `-DBACKEND=HIP -DGPU_TARGETS=$GPU_ARCH -DCODE_COVERAGE=ON -DCMAKE_BUILD_TYPE=Debug` using `amdclang`,
   installed to `$WORK/install`. Limiting `GPU_TARGETS` to your arch keeps the build small. Then the CTS is built
   against that install with `OPENVX_CONFORMANCE_VISION=ON`, **`OPENVX_CONFORMANCE_REQ_TAGS=ON`** (the requirement-tag
   tests; added only if this CTS has the option, i.e. the GitLab branch), `OPENVX_USE_PIPELINING=ON`,
   `OPENVX_USE_STREAMING=ON`, at `-O2`.
2. **CTS** - `AGO_DEFAULT_TARGET=CPU` full run in one process; `AGO_DEFAULT_TARGET=GPU` one process per suite
   (`--filter="<Suite>.*"`) so a GPU fault in one suite cannot poison the rest. Each process writes its own
   `LLVM_PROFILE_FILE=...%p.profraw`.
3. **ctest** - configures `tests/` as a standalone project (`-DBUILT_WITH_SOURCE=OFF`) with the `ROCM_PATH` *environment variable*
   pointed at the instrumented install, then runs `ctest` once with `AGO_DEFAULT_TARGET=CPU` and once with `GPU`.
   The 69 tests are: 17 `openvx_*` API programs (canny, graph, tensor, vxu_api, coverage_boost, vision_coverage,
   pipelining, reqtags, ...), the runvx GDF tests (`vx_core_test`, `runvx_test`, `openvx_gdf_tests_*`), the Python vision
   tests, remap / threshold / scale-area / color-convert / CU-mask tests, the RPP tests, and `openvx_coverage_extended`
   (CPU) + `openvx_coverage_extended_GPU` (every coverage_extended section except `kernel_fuzz`).
   `CTEST_ARGS="-E openvx_coverage_extended"` leaves out the last two, giving the original 67-test suite.
3b. **coverage_extended** - builds `tests/openvx_api_tests/coverage_extended` against the install and runs **all** its sections,
   including the long `kernel_fuzz`, once per target (see "Going beyond the baseline").
4. **Report** - `llvm-profdata merge` then `llvm-cov report|export|show` over `libopenvx.so` with `-object libvxu.so`,
   `-ignore-filename-regex='(test|conformance)'`.

## Sanity checks while running

- Step 1: the CTS cmake log must print real paths for `OPENVX_LIBRARIES`, not `/lib/libopenvx.so`.
- Step 2: `vx_test_conformance --list_tests` reports `17420 tests from 72 test cases`; the CPU report ends
  `#REPORT: ... ALL 17420 8509 7644 7644 7644 0`.
- Step 3: `ctest -N` says `Total Tests: 69` (67 with `CTEST_ARGS="-E openvx_coverage_extended"`) and cmake prints
  `MIVISIONX_BACKEND: HIP`; both passes end `100% tests passed`.
- Step 3b: `PASSED: 11099 checks passed, 0 failed` (CPU) and `PASSED: 12622 checks passed, 0 failed` (GPU), every section `PASS`.
- Step 4: `cts_plus_ctest` profraw count is in the thousands (ctest launches `runvx` many times); that is normal.

## Reproducibility notes

**Verified from a clean start (2026-12-17):** fresh `git clone` of MIVisionX, `git checkout b6943fa5`, this PR's changes applied,
CTS at the pinned GitLab commit, new `WORK=$HOME/ovx_e2e/work`, `GPU_ARCH=gfx1100`; then steps 00, 01, 02, 03, 03b and 04 exactly
as listed under "Steps", unmodified. Every suite passed and the reports gave the "Numbers to reproduce" table. The 67-test
rows came from re-running steps 03 and 04 with `CTEST_ARGS="-E openvx_coverage_extended"` in a second `WORK` that reused the
same install and CTS profiles.

Comparison with earlier runs of the same commit on the same machine:

| | Earlier runs | Fresh run |
|---|---|---|
| CTS only | 61.05% (35,980), 61.04% (35,975) | 61.05% (35,980) |
| ctest only, 67 tests | 78.50% (46,267), 78.50% (46,265) | 78.50% (46,265) |
| CTS + ctest, 67 tests | 82.31% (48,512), 82.30% (48,506) | 82.31% (48,510) |
| `all` (with coverage_extended) | 90.15% (53,131) | 90.15% (53,135) |

So expect the numbers within about +/-0.01 percentage point on the same commit and hardware; the drift is run-to-run
nondeterminism (random test inputs and timing-dependent paths), not a procedure difference.

Wall times on the reference machine (24 threads): build 19 s, CTS (CPU full + 72 GPU suites) 11.5 min, ctest (two passes)
14 min, coverage_extended 3 min, report 3 s. The build is fast because only one GPU arch is targeted.

### GitHub-fallback results

Same machine and MIVisionX commit, the four scripts run end to end with `CTS_SOURCE=auto` from an account without GitLab
access, so `00_get_cts.sh` fell back to GitHub `openvx_1.3.2` @ `0606c6e5` (`req_tags=no` in `$CTS_SRC/.cts_source`):

| | GitLab (ReqTags) | GitHub fallback |
|---|---|---|
| CTS CPU target | 7,644 / 7,644 | 5,957 / 5,957 (Vision profile: 5,091 required, all passed) |
| CTS GPU target (72 suites) | 7,644 / 7,644 | 5,957 / 5,957 |
| ctest (67 tests, both passes) | 67 / 67 | 67 / 67 |
| Lines, CTS only | 61.04% | 58.96% |
| Lines, ctest only | 78.50% | 78.50% |
| **Lines, CTS + ctest** | **82.30%** | **81.80%** (48,215 / 58,939) |
| Functions, CTS + ctest | 92.73% | 92.14% |

So the ReqTags tests are worth about 0.5 points on the combined number; everything else reproduces from public sources.
Wall time for the fallback run: get 3 s, build 13 s, CTS 11.2 min, ctest 10.4 min, report 2 s.
This fallback run used the 67-test ctest (before coverage_extended); compare it with the `CTEST_ARGS="-E openvx_coverage_extended"`
rows. The 69-test ctest and step 3b were not run against the GitHub CTS, so expect the `all` number to be slightly below
90.15% there (the ReqTags lines that coverage_extended does not also reach).

**Not verified** (do not assume it carries over): other GPUs or architectures, other ROCm versions or distros, Windows,
the OpenCL backend, running the CTS from a different source than the two above, ReqTags runs on GitHub (they do not exist
there), and the GitHub fallback combined with step 3b.
The WSL/gfx1151 attempt did **not** reproduce (599 failures in 10 suites, see pitfall 1).

## Pitfalls we hit (read before debugging)

1. **WSL + gfx1151 hangs the GPU.** Under WSL on a gfx1151 iGPU, `Graph.ReplicateNode` and `vxMultiply.Inference/0` raised
   `GPU fence timeout after 30000ms`; after that the HIP context returns error 700 for every later call, so one hang
   fails thousands of tests (a single full-suite process reported 4,690 failures). Per-suite processes limited it to
   599 failures in 10 suites. The same suites passed 100% on a bare-metal RX 7900 XT. Use native Linux for the baseline.
   Whether the cause is the arch, the WSL driver, or a kernel issue on that arch is **not determined**.
2. **Unset shell variable became `/lib/libopenvx.so`.** If `OPENVX_LIBRARIES` contains an empty variable the CTS fails
   with `No rule to make target '/lib/libopenvx.so'`. Use absolute paths and check the cmake log.
3. **Link order for the HIP runtime.** `libopenvx.so` has unresolved HIP symbols, so `libamdhip64` must be on the link
   line after it (`CMAKE_*_STANDARD_LIBRARIES`) or kept with `--no-as-needed` (`LDFLAGS` for the ctest API tests).
4. **ctest must use the instrumented install, not a packaged MIVisionX.** A packaged install can exist under
   `$ROCM_PATH/core-*/share/mivisionx`. `FindMIVISIONX.cmake` reads the `ROCM_PATH` environment variable, which is why
   step 3 exports it. The in-tree `build/tests` ctest is not usable: its API test executables are never built.
5. **`vx_rpp_roi_frames` needs HIP headers.** With `ROCM_PATH` pointed at the install, `hip/hip_runtime_api.h` is not found
   and the test fails at compile time (a harness problem, not a product bug; it passes once the real ROCm include dir is on
   `CPATH`). `03_run_ctest.sh` sets `CPATH` so this should not recur. The first baseline run hit it and re-ran it separately.
6. **Use the LLVM tools from the same ROCm as the compiler.** The profile format is versioned by the LLVM that instrumented
   the libraries; `env.sh` derives `LLVM_BIN` from `amdclang`. Multiple `core-*` installs may exist side by side.
7. **Wrong HIP device.** A build for one arch fails on a GPU of another arch (e.g. an iGPU as device 1). Set `HIP_DEV`.
8. **Git Bash on Windows** rewrites `/mnt/...` style paths when calling `wsl`; prefix with `MSYS_NO_PATHCONV=1`.
9. **Kill/timeouts.** A hung GPU process may ignore SIGTERM; `timeout -k 20 ...` is used per suite.

## What is and is not measured

- Measured: host-side C/C++ in `libopenvx.so` and `libvxu.so` (AGO engine, API layer, CPU HAF kernels, HIP host code).
- **Not measured:** HIP *device* kernels in `amd_openvx/openvx/hipvx/` (source-based coverage instruments host code only),
  and `libvx_rpp.so` / `runvx` (not in the report objects, although ctest exercises them). Add `-object` entries in
  `04_report.sh` to include `libvx_rpp.so`.
- 8,509 CTS tests are reported as *disabled* and are optional for conformance; they were not run (`--run_disabled` not used).
- 1,687 `ReqTags` tests ran, not the 2,002 in the CTS docs: the rest need feature sets that were not enabled
  (NN, IX, U1, user data object, enhanced vision). Enabling them (and building NN/IX support) would add tests and coverage.
- A CPU-only run leaves GPU host paths uncovered (denominator includes them) and vice versa; both targets are needed.

## Where the biggest gaps are (CPU-only CTS view, for ideas on raising coverage)

Low line coverage in CTS-only: `ago_haf_cpu_logical.cpp` (~11%), `ago_interface.cpp` (~39%), `ago_haf_cpu_filter.cpp` (~42%),
`ago_kernel_api.cpp` (~49%). ctest on top of the CTS covers roughly 14,000 additional lines (a rough segment-based
estimate, not an `llvm-cov` figure); the likely source is the runvx GDF tests exercising AMD-specific kernels, but that
breakdown was **not verified**. Re-derive per-file gaps from `coverage/cts_plus_ctest/report.txt` for the current commit.

## Going beyond the 82.31% baseline: 90% lines (step 3b)

`tests/openvx_api_tests/coverage_extended` holds targeted tests for code the CTS and the other tests miss. Its sections:
`kernel_fuzz` (calls every AGO kernel by name with generated arguments, forked workers), `unaligned` (every vision function on
host-handle images with odd plane offsets and strides, compared bit-exact with aligned images, at 4 geometries),
`gdf_import`, `user_kernel`, `api_objects`, `gpu_sync` (CPU / mixed / GPU graphs compared bit-exact), `verify_errors`,
`internal_kernels`. ctest runs all of them except `kernel_fuzz`; `03b_run_coverage_extended.sh` runs all of them.

```bash
# from the repository root, with WORK still exported
bash $S/03b_run_coverage_extended.sh   # after step 3; writes $WORK/profraw/CE_{CPU,GPU}
bash $S/04_report.sh                   # adds coverage/all = CTS + ctest + coverage_extended
python3 $S/unreachable.py $WORK/coverage/all/coverage.json .   # raw vs reachable numbers (2nd arg: the checkout)
python3 $S/fn_gaps.py $WORK/coverage/all/coverage.json 60      # biggest remaining gaps per function
```

`unreachable.py` must be given the checkout (it searches the sources to classify header copies and dead code); it stops
with an error if the path has no sources. It reads `coverage.lcov` from the same directory and only excludes lines that
are uncovered there (after merging every copy of a function), so the reachable percentage cannot be inflated. Expected first
three lines for the reference run:

```text
raw       lines 53135/58939 = 90.15%   functions 1319/1402 = 94.08%   (llvm-cov report: 1312/1362)
per-line   lines 53060/58871 in coverage.lcov (the exclusions below are lines uncovered there)
reachable lines 53135/57790 = 91.94%   functions 1319/1341 = 98.36%   (excluded 1149 lines, 61 functions)
```

(The script counts functions per object, so its raw function total differs from `llvm-cov report`; use the
`llvm-cov` figure, 96.33%, as the headline.)

**100% functions is not reachable without product changes.** The 50 uncovered functions are: HIP supernode code (the HIP
backend never creates supernodes), static header functions copied into translation units that never call them
(`agoCtz32` etc.), never-referenced helpers, the legacy Laplacian upsample path, stub kernels (`target_support_flags = 0`),
OpenCL-only kernels, and two internal merge kernels whose validators reject every usable argument list.

Lessons:
- **Use `%m` in `LLVM_PROFILE_FILE` for any program that forks** (`%p` is expanded once; children overwrite the parent's file).
  Children must leave through `exit()` (the sections install a crash handler that does so, with an `_exit` watchdog).
- `ulimit -c 0` for crash-heavy runs (core handling made one run 70x slower).
- `unaligned` prints `KNOWN ...` lines for cases with known product defects (ROCm/MIVisionX#1941, #1942, #1943: CPU kernels
  use aligned SSE loads/stores on user memory, bilinear constant-border warps read outside the image, HIP convolve drops
  pixels of host-handle inputs); `CE_UNALIGNED_STRICT=1` turns them into failures. `internal_kernels` prints a `KNOWN` line
  for #1945, and `kernel_fuzz` skips the WeightedAverage inputs that crash (#1944).
- `kernel_fuzz` fails when a configuration verifies but `vxProcessGraph` returns an error, except the ones listed in
  `kKnownProcessFailures` (printed as `known processing failure` and `KNOWN` rows): non_linear_filter with a non-U8 mask,
  NonLinearFilter_DATA_DATA_DATA (registered parameter order differs from the order it reads), LinearFilter_ANY_ANY
  formats without a CPU path, and the CPU-stub Canny 5x5/7x7 kernels. `CE_FUZZ_TRACE=1` prints every attempt.

## Outputs

`$WORK/coverage/{cts_only,ctest_only,cts_plus_ctest,all}/` each hold `report.txt`, `coverage.json`, `coverage.lcov`
and `html/index.html` (`all` only after step 3b). Logs are in `$WORK/logs/`, raw profiles in `$WORK/profraw/`.
