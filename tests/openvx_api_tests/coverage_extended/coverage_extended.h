/*
Copyright (c) 2015 - 2026 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

// Shared harness for the coverage_extended test program.
// Each section is a self-checking test: CHECK() records a pass or a failure with file:line.
#pragma once
#include <VX/vx.h>
#include <VX/vxu.h>
#include <vx_ext_amd.h>
#if __has_include(<openvx_backend.h>)
#include <openvx_backend.h>     // ENABLE_HIP / ENABLE_OPENCL of the installed OpenVX library
#endif
#ifndef ENABLE_HIP
#define ENABLE_HIP 0
#endif
#ifndef ENABLE_OPENCL
#define ENABLE_OPENCL 0
#endif
// tests that need the library's HIP backend (GPU-assigned user kernels, HIP buffers) check CE_OPENVX_HIP
#define CE_OPENVX_HIP ENABLE_HIP
#if defined(CE_HAVE_HIP) && !ENABLE_HIP
#error "CE_HAVE_HIP requires an OpenVX library built with the HIP backend"
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern int g_pass, g_fail;
extern bool g_verbose;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (cond) { g_pass++; }                                                \
        else {                                                                 \
            g_fail++;                                                          \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                        \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            fflush(stdout);                                                    \
        }                                                                      \
    } while (0)
#define CHECK_OK(expr) do { vx_status s_ = (expr); CHECK(s_ == VX_SUCCESS, "%s -> %d", #expr, (int)s_); } while (0)
#define CHECK_FAIL(expr) do { vx_status s_ = (expr); CHECK(s_ != VX_SUCCESS, "%s unexpectedly succeeded", #expr); } while (0)
#define CHECK_REF(ref) CHECK(vxGetStatus((vx_reference)(ref)) == VX_SUCCESS, "%s is not a valid reference (%d)", #ref, (int)vxGetStatus((vx_reference)(ref)))

// context with a quiet log callback (set CE_VERBOSE=1 to see AGO log output)
vx_context ceCreateContext();

// sections
void section_gdf_import();
void section_kernel_fuzz();
void section_user_kernel();
void section_api_objects();
void section_gpu_sync();
void section_verify_errors();
void section_unaligned();
void section_internal_kernels();

// helpers shared by sections
std::string ceTempPath(const char *tag);                    // path in a private (0700) per-run temp directory
int ceCreateFile(const std::string &path);                   // open for writing, owner-only (0600)
bool ceWriteFile(const std::string &path, const char *text); // write text to an owner-only file
std::string ceCaptureStdout(void (*fn)(void *), void *arg);
// install a crash/timeout handler that can be re-entered (SA_NODEFER): signal() blocks the signal while its handler
// runs, so a watchdog alarm could not interrupt a handler that hangs in exit()
void ceInstallHandler(int sig, void (*handler)(int));
