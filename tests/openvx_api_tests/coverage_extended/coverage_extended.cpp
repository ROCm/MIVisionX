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

// coverage_extended: targeted tests for code paths in libopenvx/libvxu that the
// Khronos CTS and the other MIVisionX tests do not reach.
// Usage: openvx_coverage_extended [section ...]   (no arguments = all sections)
// Honors AGO_DEFAULT_TARGET (CPU/GPU) like every other OpenVX program.
#include "coverage_extended.h"
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>

int g_pass = 0, g_fail = 0;
bool g_verbose = false;

static void VX_CALLBACK ceLogCallback(vx_context, vx_reference, vx_status, const vx_char string[])
{
    if (g_verbose) { printf("  [log] %s", string); fflush(stdout); }
}

vx_context ceCreateContext()
{
    vx_context context = vxCreateContext();
    if (vxGetStatus((vx_reference)context) == VX_SUCCESS)
        vxRegisterLogCallback(context, ceLogCallback, vx_false_e);
    return context;
}

// temporary files live in one private directory (mode 0700, created by mkdtemp under /tmp, not taken from the
// environment) that is removed at exit; tags are fixed strings chosen by the sections
static char g_tempDir[64];
static pid_t g_tempDirOwner;

static void ceRemoveTempDir()
{
    if (g_tempDir[0] && getpid() == g_tempDirOwner) rmdir(g_tempDir);   // only empty: each user removes its file
}

std::string ceTempPath(const char *tag)
{
    if (!g_tempDir[0]) {
        snprintf(g_tempDir, sizeof(g_tempDir), "/tmp/ce_XXXXXX");
        if (!mkdtemp(g_tempDir)) { fprintf(stderr, "ERROR: mkdtemp failed\n"); exit(2); }
        g_tempDirOwner = getpid();
        atexit(ceRemoveTempDir);
    }
    return std::string(g_tempDir) + "/" + tag;
}

// create (or truncate) a file readable and writable only by the owner
int ceCreateFile(const std::string &path)
{
    return open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
}

bool ceWriteFile(const std::string &path, const char *text)
{
    int fd = ceCreateFile(path);
    if (fd < 0) return false;
    size_t len = strlen(text);
    bool ok = write(fd, text, len) == (ssize_t)len;
    return (close(fd) == 0) && ok;
}

void ceInstallHandler(int sig, void (*handler)(int))
{
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_NODEFER;
    sigaction(sig, &sa, nullptr);
}

// run fn(arg) with stdout redirected to a temporary file and return what it printed
std::string ceCaptureStdout(void (*fn)(void *), void *arg)
{
    std::string path = ceTempPath("stdout.txt");
    fflush(stdout);
    int saved = dup(1);
    int fd = ceCreateFile(path);
    if (saved < 0 || fd < 0) { if (fd >= 0) close(fd); if (saved >= 0) close(saved); fn(arg); return ""; }
    dup2(fd, 1); close(fd);
    fn(arg);
    fflush(stdout);
    dup2(saved, 1); close(saved);
    std::string text;
    FILE *fp = fopen(path.c_str(), "rb");
    if (fp) { char buf[4096]; size_t n; while ((n = fread(buf, 1, sizeof(buf), fp)) > 0) text.append(buf, n); fclose(fp); }
    remove(path.c_str());
    return text;
}

struct Section { const char *name; void (*fn)(); };
static const Section kSections[] = {
    // kernel_fuzz and unaligned fork their workers, so they run first, before this process creates any OpenVX/HIP state
    { "kernel_fuzz", section_kernel_fuzz },
    { "unaligned", section_unaligned },
    { "gdf_import", section_gdf_import },
    { "user_kernel", section_user_kernel },
    { "api_objects", section_api_objects },
    { "gpu_sync", section_gpu_sync },
    { "verify_errors", section_verify_errors },
    { "internal_kernels", section_internal_kernels },
};

int main(int argc, char **argv)
{
    g_verbose = getenv("CE_VERBOSE") && atoi(getenv("CE_VERBOSE")) > 0;
    const char *target = getenv("AGO_DEFAULT_TARGET");
    printf("openvx_coverage_extended (AGO_DEFAULT_TARGET=%s)\n", target ? target : "<default>");
    // a misspelled section name would otherwise run nothing and report success
    for (int i = 1; i < argc; i++) {
        bool known = false;
        for (const Section &s : kSections) known = known || !strcmp(argv[i], s.name);
        if (!known) {
            fprintf(stderr, "ERROR: unknown section '%s'; sections:", argv[i]);
            for (const Section &s : kSections) fprintf(stderr, " %s", s.name);
            fprintf(stderr, "\n");
            return 2;
        }
    }
    for (const Section &s : kSections) {
        bool run = (argc < 2);
        for (int i = 1; i < argc; i++) if (!strcmp(argv[i], s.name)) run = true;
        if (!run) continue;
        int f0 = g_fail, p0 = g_pass;
        printf("== section %s\n", s.name); fflush(stdout);
        s.fn();
        printf("%s section %s: %d checks passed, %d failed\n", (g_fail == f0) ? "PASS" : "FAIL", s.name, g_pass - p0, g_fail - f0);
        fflush(stdout);
    }
    printf("%s: %d checks passed, %d failed\n", g_fail ? "FAILED" : "PASSED", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
