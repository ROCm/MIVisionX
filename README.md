[![MIT licensed](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![doc](https://img.shields.io/badge/doc-readthedocs-blueviolet)](https://rocm.docs.amd.com/projects/MIVisionX/en/latest/)
[![version](https://img.shields.io/badge/version-4.0.0-blue)](CHANGELOG.md#mivisionx-400)
[![AMD OpenVX CI](https://github.com/ROCm/MIVisionX/actions/workflows/conformance.yml/badge.svg?branch=develop)](https://github.com/ROCm/MIVisionX/actions/workflows/conformance.yml)
[![AMD OpenVX CI (HIP)](https://github.com/ROCm/MIVisionX/actions/workflows/conformance-hip.yml/badge.svg?branch=develop)](https://github.com/ROCm/MIVisionX/actions/workflows/conformance-hip.yml)

<p align="center"><img width="70%" src="https://raw.githubusercontent.com/ROCm/MIVisionX/develop/docs/data/MIVisionX.png" /></p>

AMD MIVisionX is a computer vision toolkit built around a highly optimized, conformant open-source implementation of the <a href="https://registry.khronos.org/OpenVX/specs/1.3.2/html/OpenVX_Specification_1_3_2.html" target="_blank">Khronos OpenVX&trade; 1.3.2</a> specification. The [AMD OpenVX&trade;](amd_openvx/README.md) engine implements the full [Vision Conformance Feature Set](amd_openvx/README.md#openvx-132-vision-conformance) and the [graph pipelining, streaming and event-queue extension](https://registry.khronos.org/OpenVX/extensions/vx_khr_pipelining/1.1/html/vx_khr_pipelining_1_1_0.html) (`vx_khr_pipelining`), and runs the same graph on the `CPU`, on an AMD GPU through `HIP`, or through `OpenCL`.

As of the `4.0.0` release, MIVisionX ships three components: the AMD OpenVX&trade; engine, the [AMD RPP](amd_openvx_extensions/amd_rpp/README.md) OpenVX extension, and the [RunVX](utilities/runvx/README.md) graph executor. See the [4.0.0 release notes](CHANGELOG.md#mivisionx-400) for what was removed.

## Quick start

Build from source on Linux and run the Canny edge-detection sample. The default build targets the `HIP` backend and needs the [ROCm Core SDK](#libraries); add `-DGPU_SUPPORT=OFF` for a CPU-only build that needs no ROCm or GPU.

```shell
sudo apt install cmake                       # or your distribution's equivalent
git clone https://github.com/ROCm/MIVisionX.git
cd MIVisionX
mkdir build && cd build
cmake ..                                     # add -DGPU_SUPPORT=OFF for CPU-only, -DBACKEND=OCL for OpenCL
make -j$(nproc)
sudo make install                            # installs under /opt/rocm by default

export PATH=$PATH:/opt/rocm/bin
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/rocm/lib
runvx /opt/rocm/share/mivisionx/samples/gdf/canny.gdf
```

<p align="center"><img width="60%" src="https://raw.githubusercontent.com/ROCm/MIVisionX/develop/samples/images/canny_image.PNG" /></p>

Not sure your machine is ready? `python3 mivisionx-check.py` reports the OS, compiler, ROCm, HIP, OpenCL, RPP, OpenMP, OpenCV, OpenSSL and GPU devices it finds, with no arguments.

## Components

| Component | Description |
|-----------|-------------|
| [AMD OpenVX&trade;](amd_openvx/README.md) | The OpenVX 1.3.2 engine (`libopenvx`) and the VXU immediate-mode library (`libvxu`). Includes the AMD Graph Optimizer (AGO), CPU kernels with SSE4.2 / AVX2 vectorization, and HIP and OpenCL GPU kernels. |
| [amd_rpp](amd_openvx_extensions/amd_rpp/README.md) | OpenVX extension (`libvx_rpp`) exposing [ROCm Performance Primitives](https://github.com/ROCm/rpp) (RPP) image and tensor augmentation kernels, used by [rocAL](https://github.com/ROCm/rocAL). `CPU` and `HIP` backends only; built CPU-only when the core uses `OpenCL`. |
| [RunVX](utilities/runvx/README.md) | Command-line utility that executes OpenVX graphs described in [GDF](utilities/runvx/README.md#runvx-usage-and-gdf-syntax) text files, with optional OpenCV display and checksum plugins. |
| [Samples](samples/README.md) | GDF graphs (Canny, skin-tone detection, live camera variants) and [C samples](samples/c_samples) for a basic graph and for the pipelining extension. |
| [Applications](apps/README.md) | Full programs built separately against an installed MIVisionX, using OpenVX and OpenCV: [adas_pipeline](apps/adas_pipeline/README.md), a multi-camera surround-view lane pipeline that compares pipelined and unpipelined execution across CPU and GPU; [bubble_pop](apps/bubble_pop), an interactive demo; [optical_flow](apps/optical_flow/README.md), optical flow on a video or live stream. |
| [Tests](tests) | Khronos OpenVX CTS runner, API tests, GDF regression suites and vision node tests; installed under `share/mivisionx/test` for `ctest`. |

## Prerequisites

### Hardware

* **CPU**: x86-64 with SSE4.2, AVX2, FMA and BMI2, which covers every AMD Zen and Intel Haswell (2013) or newer processor. The engine checks these at context creation and refuses to run on an older CPU rather than fault later.
* **GPU** (optional): [AMD Radeon&trade; Graphics / AMD Instinct&trade; Accelerators](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html) and [AMD Radeon&trade; Mobile/Embedded APUs](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html) supported by your ROCm release. By default a HIP build compiles device code for `gfx908`, `gfx90a`, `gfx942`, `gfx950`, `gfx1030`, `gfx1031`, `gfx1032`, `gfx1100`, `gfx1101`, `gfx1102`, `gfx1150`, `gfx1151`, `gfx1152`, `gfx1153`, `gfx1200` and `gfx1201`, plus `gfx1250`, `gfx1250-strict` and `gfx1251` when the installed compiler supports them. Use `-DGPU_TARGETS` to build for a subset.

> [!IMPORTANT]
> MIVisionX can be built for CPU only. For GPU acceleration via the `HIP` or `OpenCL` backend, an AMD GPU or APU is required.

### Operating systems

| Platform | Supported versions | Backends |
|----------|--------------------|----------|
| Linux (Ubuntu) | `22.04` / `24.04` | `CPU`, `HIP`, `OpenCL` |
| Linux (RedHat) | `8` / `9` | `CPU`, `HIP`, `OpenCL` |
| Linux (SLES) | `15-SP7` | `CPU`, `HIP`, `OpenCL` |
| Windows | `10` / `11` | `CPU`, `OpenCL` (default) |
| macOS | Ventura `13` / Sonoma `14` / Sequoia `15` | `CPU` only (Intel Macs; the CPU kernels require x86-64) |

### Libraries

The **ROCm Core SDK** (ROCm `7.13` or later) provides everything MIVisionX needs to build for a GPU: the HIP and OpenCL runtimes, the `amdclang++` compiler, OpenMP, the `half` (float16) library, and `RPP` (`3.1.0` or later). Install it by following the [ROCm install guide](https://rocm.docs.amd.com/en/latest/install/rocm.html) for your GPU and distribution. Beyond that:

| Package | Minimum version | Notes |
|---------|-----------------|-------|
| C++ compiler | `C++17` with `OpenMP` and threads | `amdclang++` from the Core SDK is used when present; GCC or Clang otherwise. On `Ubuntu 22.04` also install `libstdc++-12-dev`. |
| CMake | `3.10` | from your distribution's package manager |
| OpenCV | `3.X` / `4.X` | optional. Used by `RunVX` for image and video display, and by the sample applications. |
| OpenSSL / libcrypto | any | optional, Linux only. Enables MD5 checksums in `RunVX` `compare` commands; a built-in fallback is used when absent, and Windows uses `wincrypt.h`. |

### Tested configurations

| Component | Version |
|-----------|---------|
| ROCm | `7.13` or later (ROCm Core SDK) |
| RPP | `3.1.0` |
| OpenCV | `4.5.4` (Ubuntu 22.04) / `4.6` (Ubuntu 24.04) |

## Installation

> [!IMPORTANT]
> MIVisionX `4.0.0` is built from source on the ROCm Core SDK (ROCm `7.13` or later), or as a CPU-only build on any supported platform. The `mivisionx` packages shipped with ROCm `7.2.x` and earlier are the previous `3.6.0` release; see [package install](#package-install-mivisionx-360-on-rocm-72x-and-earlier) if that is what you need.

### Linux: build from source

```shell
sudo apt install cmake                       # or your distribution's equivalent

git clone https://github.com/ROCm/MIVisionX.git
cd MIVisionX
mkdir build && cd build
cmake ..                                     # HIP backend (default)
make -j$(nproc)
sudo make install
```

Pick the backend with `-DBACKEND`, or build without any GPU support:

```shell
cmake .. -DBACKEND=OCL          # OpenCL backend; amd_rpp is built CPU-only
cmake .. -DGPU_SUPPORT=OFF      # CPU only; no ROCm or GPU required
```

#### CMake options

| Option | Values | Default | Description |
|--------|--------|---------|-------------|
| `BACKEND` | `HIP`, `OCL` (or `OPENCL`), `CPU` (or `host`) | `HIP` on Linux, `OpenCL` on Windows, `CPU` on macOS | GPU backend. `CPU` also turns `GPU_SUPPORT` off. |
| `GPU_SUPPORT` | `ON` / `OFF` | `ON` (forced `OFF` on macOS) | Build GPU kernels for the selected backend. |
| `GPU_TARGETS` | semicolon-separated `gfx` list | all supported architectures (see [Hardware](#hardware)) | HIP device code targets. Limiting the list shortens the build and shrinks `libopenvx`. The `GPU_ARCHS` environment variable is honoured as well. |
| `OPENVX_USE_PIPELINING` | `ON` / `OFF` | `ON` | Build the `vx_khr_pipelining` graph pipelining, streaming and event-queue extension. |
| `MIVISIONX_ENABLE_ROCPROF` | `ON` / `OFF` | `OFF` | Emit ROCTX markers so graph execution can be traced with `rocprofv3`; see [Profiling](amd_openvx/README.md#profiling-with-rocprof--roctx). |
| `CODE_COVERAGE` | `ON` / `OFF` | `OFF` | LLVM source-based coverage instrumentation (used by CI). |
| `ROCM_PATH` | path | `$ROCM_PATH` or `/opt/rocm` | Where the ROCm Core SDK is installed. |
| `CMAKE_INSTALL_PREFIX` | path | `ROCM_PATH` | Install location; MIVisionX installs alongside ROCm by default. |
| `CMAKE_BUILD_TYPE` | `Release`, `Debug`, ... | `Release` | Standard CMake build type. |

### Package install (MIVisionX 3.6.0 on ROCm 7.2.x and earlier)

ROCm `7.2.x` and earlier ship prebuilt MIVisionX `3.6.0` packages for the `HIP` backend, with runtime libraries, development headers, and a `ctest` verification module.

| Distro | Command |
|--------|---------|
| Ubuntu | `sudo apt-get install mivisionx mivisionx-dev mivisionx-test` |
| RedHat | `sudo yum install mivisionx mivisionx-devel mivisionx-test` |
| SLES | `sudo zypper install mivisionx mivisionx-devel mivisionx-test` |

For `4.0.0`, the `OpenCL` backend, or ROCm `7.13` and later, build from source.

### Windows

* Windows SDK and a C++17 toolchain (Visual Studio 2019 or later)
* [CMake](https://cmake.org/download/) `3.10` or later
* Latest AMD [drivers](https://www.amd.com/en/support)
* [OpenCL SDK](https://github.com/GPUOpen-LibrariesAndSDKs/OCL-SDK/releases/tag/1.0) for the OpenCL backend

Windows supports the `OpenCL` (default) and `CPU` backends; `HIP` is Linux only. Build with CMake from the command line or open the generated solution in Visual Studio:

```shell
git clone https://github.com/ROCm/MIVisionX.git
cd MIVisionX

# OpenCL backend (default; requires the OpenCL SDK)
cmake -B build
cmake --build build --config Release

# CPU only (no GPU or OpenCL SDK required)
cmake -B build -DGPU_SUPPORT=OFF
cmake --build build --config Release
```

### macOS

macOS supports the `CPU` backend only, on Intel Macs. Follow the [macOS build and install guide](docs/install/MIVisionX-macOS-install.rst) ([published version](https://rocm.docs.amd.com/projects/MIVisionX/en/latest/install/MIVisionX-macOS-install.html)), which installs the prerequisites with Homebrew.

## Verify the installation

### Linux and macOS

`make install` copies files under the install prefix, `/opt/rocm` by default:

| Path | Contents |
|------|----------|
| `/opt/rocm/bin` | Executables (`runvx`) |
| `/opt/rocm/lib` | Libraries (`libopenvx.so`, `libvxu.so`, `libvx_rpp.so`) |
| `/opt/rocm/include/mivisionx` | Header files (`VX/`, `vx_ext_amd.h`, `vx_ext_rpp.h`) |
| `/opt/rocm/share/mivisionx` | Samples, apps and tests |
| `/opt/rocm/share/doc/mivisionx` | Documentation |

Run a sample graph:

```shell
export PATH=$PATH:/opt/rocm/bin
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/rocm/lib      # macOS: DYLD_LIBRARY_PATH
runvx /opt/rocm/share/mivisionx/samples/gdf/canny.gdf
```

More samples are described in [samples/README.md](samples/README.md). Run the installed test suite with `ctest`; it exercises `runvx`, the GDF suites and, when available, the `amd_rpp` extension and OpenCV-based comparisons:

```shell
mkdir mivisionx-test && cd mivisionx-test
cmake /opt/rocm/share/mivisionx/test/
ctest -VV
```

### Windows

Run `RunVX` on a sample graph from the repo root:

```shell
.\build\bin\Release\runvx.exe samples\gdf\skintonedetect.gdf
```

## Runtime configuration

The engine reads these environment variables. None are required.

| Variable | Values | Effect |
|----------|--------|--------|
| `AGO_DEFAULT_TARGET` | `CPU`, `GPU` | Device a node runs on when the graph does not pin it. On a GPU build the default is `GPU`; set `CPU` to run the same graph on the CPU kernels. |
| `AGO_LOG_STDERR` | `1` | Also print OpenVX log messages to stderr, even without a `vxRegisterLogCallback` handler. |
| `AGO_DUMP_GRAPH` | `1` | Print each graph to stdout before and after optimization at `vxVerifyGraph`. |
| `AGO_THREAD_CONFIG` | `0`, `1` | Bit 0 enables a separate scheduling thread per graph (default `1`). |
| `MIVISIONX_HIP_CU_COUNT` | integer | Limit HIP kernels to the first N compute units (N workgroup processors on RDNA, see below) by creating the HIP stream with a CU mask. |
| `GPU_ENABLE_WGP_MODE` | `0`, `1` | On RDNA GPUs (gfx10+) the CU-mask units are workgroup processors of two CUs each. Set `0` to count single CUs instead. |
| `MIVISIONX_ROCPROF` | `1` | Emit ROCTX markers at run time. Requires a build with `MIVISIONX_ENABLE_ROCPROF=ON`. |
| `AGO_OPENCL_PLATFORM` | integer | OpenCL backend: index of the platform to use when more than one is installed. |
| `AGO_OPENCL_DEVICE_INFO` | integer | OpenCL backend: device index override for the context's affinity. |
| `AGO_OPENCL_BUILD_OPTIONS` | string | OpenCL backend: extra options passed to `clBuildProgram`. |
| `AGO_DUMP_GPU` | path prefix | OpenCL backend: write each generated kernel source to `<prefix>-<group>.cl`. |

## Documentation

* [Published documentation](https://rocm.docs.amd.com/projects/MIVisionX/en/latest/), including the [install guides](docs/install) for Linux, Windows and macOS.
* Component details: [AMD OpenVX](amd_openvx/README.md), [amd_rpp](amd_openvx_extensions/amd_rpp/README.md), [RunVX and the GDF syntax](utilities/runvx/README.md).

Build the Sphinx documentation locally:

```shell
cd docs
pip3 install -r sphinx/requirements.txt
python3 -m sphinx -T -E -b html -d _build/doctrees -D language=en . _build/html
```

Doxygen API docs:

```shell
cd docs/doxygen && doxygen Doxyfile
```

## Contributing

Pull requests are welcome against the `develop` branch. Every PR runs the OpenVX conformance test suite on the `CPU` backend and, on AMD GPU runners, on the `HIP` backend, together with CodeQL and a security scan; a change is expected to keep them green. Please add an entry under `Unreleased` in [CHANGELOG.md](CHANGELOG.md) for anything a user would notice. To report a problem, use the [issue template](https://github.com/ROCm/MIVisionX/issues/new/choose).

## Technical support

File a bug on [GitHub issues](https://github.com/ROCm/MIVisionX/issues) or email `mivisionx.support@amd.com`.

## Release notes

Review all notable [changes](CHANGELOG.md#changelog-for-mivisionx) with the latest release.
