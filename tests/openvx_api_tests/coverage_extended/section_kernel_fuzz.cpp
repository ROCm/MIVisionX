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

// Section "kernel_fuzz": a deterministic, signature-driven driver for every kernel registered in the
// context, including the AMD-internal com.amd.openvx.* kernels that the graph optimizer only emits
// for some inputs. For each kernel it
//   1. reads the parameter signature (type, direction, state) through the public kernel API,
//   2. builds candidate objects for each parameter from a pool (all image formats at aligned, odd and
//      ROI/unaligned sizes, every scalar type, arrays, thresholds, matrices, AGO-internal objects ...),
//      ranked by hints taken from the AMD kernel naming convention (Op_<outputs>_<inputs>_...),
//   3. searches the candidate space best-first until a configuration verifies, processes it, then
//      verifies/processes the neighbours of that configuration (other sizes, values, formats).
// Failed verifications are intended: they drive the validator error paths.
// Standard kernels are additionally verified with the optimizer's divide step disabled, which keeps
// the org.khronos.openvx.* node itself in the graph.
//
// Every chunk of kernels runs in a forked child (no OpenVX/HIP state exists in the parent), so a
// crash inside the library is reported with the exact kernel/configuration and the run continues.
// Environment: CE_FUZZ_KERNELS=<substring> restricts the kernels, CE_FUZZ_BUDGET=<n> sets the search
// budget per kernel (default 96), CE_FUZZ_LIST=1 prints the per-kernel result table,
// CE_FUZZ_RANGE=<a>:<b> fuzzes only kernels a..b-1 of the enumerated list, CE_FUZZ_CHUNK=<n> sets the
// number of kernels per child process (default 8).
#include "coverage_extended.h"
#include <algorithm>
#include <map>
#include <queue>
#include <set>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

const vx_uint32 kFlagsNormal   = 0x6;   // keep unused outputs and copy nodes, so the fuzzed node always runs
const vx_uint32 kFlagsNoDivide = 0x7;   // ... and do not divide standard kernels into AMD kernels
const int kMaxKernels = 1024;

struct KernelResult {
    char name[VX_MAX_KERNEL_NAME];
    int tried, verified, processed, process_failed, crashed;
    int known_process_failed;      // the part of process_failed that kKnownProcessFailures expects
    char pfail_desc[256];          // first processing failure that is not expected
};
struct Shared {
    int nk;
    int known_skipped;
    int cur_kernel, cur_attempt;   // the attempt being evaluated; cur_kernel is -1 outside evaluate()
    int last_kernel;               // kernel of the most recent attempt (for reporting crashes outside an attempt)
    char cur_desc[512];
    KernelResult k[kMaxKernels];
};
Shared *g_sh = nullptr;
bool g_trace = false;   // CE_FUZZ_TRACE=1: print every configuration before it is evaluated

// ---------------------------------------------------------------------------------------------
// deterministic pseudo-random numbers
struct Lcg {
    vx_uint32 s;
    explicit Lcg(vx_uint32 seed) : s(seed ? seed : 1) {}
    vx_uint32 next() { s = s * 1664525u + 1013904223u; return s >> 8; }
    vx_uint32 below(vx_uint32 n) { return n ? next() % n : 0; }
};
vx_uint32 hashName(const char *p) { vx_uint32 h = 2166136261u; while (*p) h = (h ^ (vx_uint8)*p++) * 16777619u; return h; }

// ---------------------------------------------------------------------------------------------
// object pool
struct PoolItem {
    std::string tag;     // e.g. "img:U008:64x48a", "sc:FLOAT32:0.5", "arr:KEYPOINT:a"
    vx_reference ref;
    vx_enum type;        // object type (VX_TYPE_IMAGE, ...)
    vx_df_image fmt;     // image format (images only)
    vx_enum sub;         // scalar data type / array item type
};

struct Pool {
    vx_context ctx = nullptr;
    vx_graph reg_graph = nullptr;
    std::vector<PoolItem> items;
    std::vector<vx_reference> owned;

    void add(const std::string &tag, vx_reference r, vx_df_image fmt = 0, vx_enum sub = 0) {
        if (!r || vxGetStatus(r) != VX_SUCCESS) return;
        vx_enum t = 0;
        vxQueryReference(r, VX_REFERENCE_TYPE, &t, sizeof(t));
        items.push_back({ tag, r, t, fmt, sub });
        owned.push_back(r);
    }
    ~Pool() {
        for (vx_reference &r : owned) vxReleaseReference(&r);
        if (reg_graph) vxReleaseGraph(&reg_graph);
    }
};

std::string fmtStr(vx_df_image f) { char s[5]; memcpy(s, &f, 4); s[4] = 0; return s; }

void fillImage(vx_image img, Lcg &rng)
{
    vx_uint32 w = 0, h = 0; vx_size planes = 0; vx_df_image fmt = 0;
    vxQueryImage(img, VX_IMAGE_WIDTH, &w, sizeof(w));
    vxQueryImage(img, VX_IMAGE_HEIGHT, &h, sizeof(h));
    vxQueryImage(img, VX_IMAGE_PLANES, &planes, sizeof(planes));
    vxQueryImage(img, VX_IMAGE_FORMAT, &fmt, sizeof(fmt));
    vx_rectangle_t rect = { 0, 0, w, h };
    for (vx_uint32 p = 0; p < (vx_uint32)planes; p++) {
        vx_map_id id; vx_imagepatch_addressing_t addr; void *ptr = nullptr;
        if (vxMapImagePatch(img, &rect, p, &id, &addr, &ptr, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST, VX_NOGAP_X) != VX_SUCCESS) continue;
        vx_uint32 pw = addr.dim_x * addr.scale_x / VX_SCALE_UNITY, ph = addr.dim_y * addr.scale_y / VX_SCALE_UNITY;
        size_t rowbytes = addr.stride_x ? (size_t)pw * addr.stride_x : ((size_t)pw * addr.stride_x_bits + 7) / 8;
        if (addr.stride_y > 0 && rowbytes > (size_t)addr.stride_y) rowbytes = addr.stride_y;
        for (vx_uint32 y = 0; y < ph; y++) {
            vx_uint8 *row = (vx_uint8 *)ptr + (size_t)y * addr.stride_y;
            if (fmt == VX_DF_IMAGE_F32_AMD || fmt == VX_DF_IMAGE_F32x3_AMD) {
                for (size_t x = 0; x + 4 <= rowbytes; x += 4) { vx_float32 v = (vx_float32)(rng.below(2000)) - 500.0f; memcpy(row + x, &v, 4); }
            }
            else {
                for (size_t x = 0; x < rowbytes; x++) row[x] = (vx_uint8)rng.next();
            }
        }
        vxUnmapImagePatch(img, id);
    }
}

void fillArray(vx_array arr, vx_enum itype, vx_size count, Lcg &rng)
{
    vx_size isz = 0;
    vxQueryArray(arr, VX_ARRAY_ITEMSIZE, &isz, sizeof(isz));
    if (!isz) return;
    std::vector<vx_uint8> buf(isz * count, 0);
    for (vx_size i = 0; i < count; i++) {
        vx_uint8 *it = &buf[i * isz];
        vx_int32 x = 2 + (vx_int32)rng.below(56), y = 2 + (vx_int32)rng.below(40);
        if (itype == VX_TYPE_KEYPOINT) {
            vx_keypoint_t k = { x, y, (vx_float32)rng.below(1000), 1.0f, 0.0f, 1, 0.0f };
            memcpy(it, &k, sizeof(k));
        }
        else if (itype == VX_TYPE_COORDINATES2D) { vx_coordinates2d_t c = { (vx_uint32)x, (vx_uint32)y }; memcpy(it, &c, sizeof(c)); }
        else if (itype == VX_TYPE_COORDINATES3D) { vx_coordinates3d_t c = { (vx_uint32)x, (vx_uint32)y, 1 }; memcpy(it, &c, sizeof(c)); }
        else if (itype == VX_TYPE_RECTANGLE) { vx_rectangle_t r = { (vx_uint32)x / 2, (vx_uint32)y / 2, (vx_uint32)x, (vx_uint32)y }; memcpy(it, &r, sizeof(r)); }
        else if (itype == AGO_TYPE_KEYPOINT_XYS) {
            struct { vx_int16 x, y; vx_float32 s; } k = { (vx_int16)x, (vx_int16)y, (vx_float32)rng.below(1000) };
            memcpy(it, &k, sizeof(k) < isz ? sizeof(k) : isz);
        }
        else if (itype == VX_TYPE_FLOAT32) { vx_float32 f = (vx_float32)rng.below(100) / 10.0f; memcpy(it, &f, 4); }
        else { for (vx_size b = 0; b < isz; b++) it[b] = (vx_uint8)rng.below(64); }
    }
    vxAddArrayItems(arr, count, buf.data(), isz);
}

struct RegHolder { std::map<std::string, vx_reference> refs; };
void VX_CALLBACK poolRegistry(void *obj, vx_reference ref, const char *name, const char *)
{
    static_cast<RegHolder *>(obj)->refs[name] = ref;
}

void buildPool(Pool &P)
{
    vx_context ctx = P.ctx;
    Lcg rng(12345);
    // images: every format at aligned (64x48, twice), small (32x24), odd (61x37 / 62x38 for subsampled formats)
    // sizes, plus an unaligned ROI (x offset 2) of each 64x48 image
    const vx_df_image fmts[] = { VX_DF_IMAGE_U8, VX_DF_IMAGE_S16, VX_DF_IMAGE_U1, VX_DF_IMAGE_RGB, VX_DF_IMAGE_RGBX,
        VX_DF_IMAGE_U16, VX_DF_IMAGE_U32, VX_DF_IMAGE_S32, VX_DF_IMAGE_UYVY, VX_DF_IMAGE_YUYV, VX_DF_IMAGE_IYUV,
        VX_DF_IMAGE_NV12, VX_DF_IMAGE_NV21, VX_DF_IMAGE_YUV4, VX_DF_IMAGE_F32_AMD, VX_DF_IMAGE_F32x3_AMD };
    for (vx_df_image f : fmts) {
        bool sub = (f == VX_DF_IMAGE_UYVY || f == VX_DF_IMAGE_YUYV || f == VX_DF_IMAGE_IYUV || f == VX_DF_IMAGE_NV12 || f == VX_DF_IMAGE_NV21);
        struct { vx_uint32 w, h; const char *t; } sizes[] = { { 64, 48, "64x48a" }, { 64, 48, "64x48b" }, { 32, 24, "32x24" },
                                                              { sub ? 62u : 61u, sub ? 38u : 37u, "odd" }, { 128, 96, "128x96" } };
        vx_image base = nullptr;
        for (auto &s : sizes) {
            vx_image img = vxCreateImage(ctx, s.w, s.h, f);
            if (vxGetStatus((vx_reference)img) != VX_SUCCESS) continue;
            fillImage(img, rng);
            P.add("img:" + fmtStr(f) + ":" + s.t, (vx_reference)img, f);
            if (!base) base = img;
        }
        if (base) {
            vx_rectangle_t r = { 2, 2, 62, 46 };
            vx_image roi = vxCreateImageFromROI(base, &r);
            if (vxGetStatus((vx_reference)roi) == VX_SUCCESS) P.add("img:" + fmtStr(f) + ":roi", (vx_reference)roi, f);
            vx_image roi2 = vxCreateImageFromROI(base, &r);
            if (vxGetStatus((vx_reference)roi2) == VX_SUCCESS) P.add("img:" + fmtStr(f) + ":roib", (vx_reference)roi2, f);
        }
    }
    {   vx_pixel_value_t pv; memset(&pv, 0, sizeof(pv)); pv.U8 = 77;
        P.add("img:U008:uniform", (vx_reference)vxCreateUniformImage(ctx, 64, 48, VX_DF_IMAGE_U8, &pv), VX_DF_IMAGE_U8); }

    // scalars: one of each type first (the search tries types before values), then value variants
    struct S { vx_enum t; double v; const char *tag; };
    const S scal[] = {
        { VX_TYPE_FLOAT32, 0.5, "0.5" }, { VX_TYPE_INT32, 3, "3" }, { VX_TYPE_UINT32, 5, "5" },
        { VX_TYPE_ENUM, VX_CONVERT_POLICY_SATURATE, "SAT" }, { VX_TYPE_BOOL, 1, "true" }, { VX_TYPE_SIZE, 5, "5" },
        { VX_TYPE_UINT8, 100, "100" }, { VX_TYPE_INT16, 7, "7" }, { VX_TYPE_UINT16, 9, "9" }, { VX_TYPE_INT8, 2, "2" },
        { VX_TYPE_INT64, 4, "4" }, { VX_TYPE_UINT64, 4, "4" }, { VX_TYPE_FLOAT64, 0.25, "0.25" },
        { VX_TYPE_DF_IMAGE, VX_DF_IMAGE_U8, "U8" }, { VX_TYPE_CHAR, 65, "A" },
        { VX_TYPE_ENUM, VX_CONVERT_POLICY_WRAP, "WRAP" }, { VX_TYPE_ENUM, VX_ROUND_POLICY_TO_ZERO, "TO_ZERO" },
        { VX_TYPE_ENUM, VX_ROUND_POLICY_TO_NEAREST_EVEN, "TO_NEAREST_EVEN" },
        { VX_TYPE_ENUM, VX_INTERPOLATION_NEAREST_NEIGHBOR, "NN" }, { VX_TYPE_ENUM, VX_INTERPOLATION_BILINEAR, "BILINEAR" },
        { VX_TYPE_ENUM, VX_INTERPOLATION_AREA, "AREA" }, { VX_TYPE_ENUM, VX_NORM_L1, "L1" }, { VX_TYPE_ENUM, VX_NORM_L2, "L2" },
        { VX_TYPE_ENUM, VX_CHANNEL_0, "CH0" }, { VX_TYPE_ENUM, VX_CHANNEL_1, "CH1" }, { VX_TYPE_ENUM, VX_CHANNEL_2, "CH2" },
        { VX_TYPE_ENUM, VX_CHANNEL_3, "CH3" }, { VX_TYPE_ENUM, VX_CHANNEL_R, "R" }, { VX_TYPE_ENUM, VX_CHANNEL_G, "G" },
        { VX_TYPE_ENUM, VX_CHANNEL_B, "B" }, { VX_TYPE_ENUM, VX_CHANNEL_A, "A" }, { VX_TYPE_ENUM, VX_CHANNEL_Y, "Y" },
        { VX_TYPE_ENUM, VX_CHANNEL_U, "U" }, { VX_TYPE_ENUM, VX_CHANNEL_V, "V" },
        { VX_TYPE_ENUM, VX_NONLINEAR_FILTER_MEDIAN, "MEDIAN" }, { VX_TYPE_ENUM, VX_NONLINEAR_FILTER_MIN, "MIN" },
        { VX_TYPE_ENUM, VX_NONLINEAR_FILTER_MAX, "MAX" }, { VX_TYPE_ENUM, VX_TERM_CRITERIA_BOTH, "BOTH" },
        { VX_TYPE_ENUM, VX_TERM_CRITERIA_ITERATIONS, "ITER" }, { VX_TYPE_ENUM, VX_TERM_CRITERIA_EPSILON, "EPS" },
        { VX_TYPE_ENUM, VX_THRESHOLD_TYPE_BINARY, "BINARY" }, { VX_TYPE_ENUM, 0x12345, "BAD" },
        { VX_TYPE_FLOAT32, 0.04, "0.04" }, { VX_TYPE_FLOAT32, 1.0, "1.0" }, { VX_TYPE_FLOAT32, 0.0, "0" },
        { VX_TYPE_FLOAT32, 5.0, "5.0" }, { VX_TYPE_FLOAT32, 100.0, "100" }, { VX_TYPE_FLOAT32, 2.0, "2.0" }, { VX_TYPE_FLOAT32, -1.0, "-1" },
        { VX_TYPE_INT32, 5, "5" }, { VX_TYPE_INT32, 7, "7" }, { VX_TYPE_INT32, 1, "1" }, { VX_TYPE_INT32, 0, "0" }, { VX_TYPE_INT32, -1, "-1" },
        { VX_TYPE_INT32, 9, "9" },
        { VX_TYPE_UINT32, 1, "1" }, { VX_TYPE_UINT32, 0, "0" }, { VX_TYPE_UINT32, 3, "3" }, { VX_TYPE_UINT32, 10, "10" }, { VX_TYPE_UINT32, 255, "255" },
        { VX_TYPE_BOOL, 0, "false" }, { VX_TYPE_SIZE, 3, "3" }, { VX_TYPE_SIZE, 7, "7" }, { VX_TYPE_SIZE, 0, "0" }, { VX_TYPE_SIZE, 100, "100" },
        { VX_TYPE_UINT8, 0, "0" }, { VX_TYPE_UINT8, 255, "255" }, { VX_TYPE_INT16, -3, "-3" }, { VX_TYPE_UINT16, 0, "0" },
    };
    for (const S &s : scal) {
        vx_uint8 buf[16] = { 0 };
        switch (s.t) {
            case VX_TYPE_FLOAT32: { vx_float32 v = (vx_float32)s.v; memcpy(buf, &v, 4); break; }
            case VX_TYPE_FLOAT64: { vx_float64 v = s.v; memcpy(buf, &v, 8); break; }
            case VX_TYPE_INT64: case VX_TYPE_UINT64: { vx_int64 v = (vx_int64)s.v; memcpy(buf, &v, 8); break; }
            case VX_TYPE_SIZE: { vx_size v = (vx_size)s.v; memcpy(buf, &v, sizeof(v)); break; }
            case VX_TYPE_BOOL: { vx_bool v = s.v ? vx_true_e : vx_false_e; memcpy(buf, &v, sizeof(v)); break; }
            case VX_TYPE_UINT8: case VX_TYPE_INT8: case VX_TYPE_CHAR: { vx_uint8 v = (vx_uint8)(vx_int32)s.v; buf[0] = v; break; }
            case VX_TYPE_INT16: case VX_TYPE_UINT16: { vx_int16 v = (vx_int16)s.v; memcpy(buf, &v, 2); break; }
            default: { vx_int32 v = (vx_int32)(vx_int64)s.v; memcpy(buf, &v, 4); break; }
        }
        const char *tn = "?";
        switch (s.t) {
            case VX_TYPE_FLOAT32: tn = "FLOAT32"; break; case VX_TYPE_FLOAT64: tn = "FLOAT64"; break;
            case VX_TYPE_INT32: tn = "INT32"; break; case VX_TYPE_UINT32: tn = "UINT32"; break;
            case VX_TYPE_INT64: tn = "INT64"; break; case VX_TYPE_UINT64: tn = "UINT64"; break;
            case VX_TYPE_ENUM: tn = "ENUM"; break; case VX_TYPE_BOOL: tn = "BOOL"; break; case VX_TYPE_SIZE: tn = "SIZE"; break;
            case VX_TYPE_UINT8: tn = "UINT8"; break; case VX_TYPE_INT8: tn = "INT8"; break; case VX_TYPE_CHAR: tn = "CHAR"; break;
            case VX_TYPE_INT16: tn = "INT16"; break; case VX_TYPE_UINT16: tn = "UINT16"; break; case VX_TYPE_DF_IMAGE: tn = "DF_IMAGE"; break;
        }
        P.add(std::string("sc:") + tn + ":" + s.tag, (vx_reference)vxCreateScalar(ctx, s.t, buf), 0, s.t);
    }

    // arrays (two of each, so inputs and outputs can be different objects)
    const struct { vx_enum t; const char *n; } atypes[] = { { VX_TYPE_KEYPOINT, "KEYPOINT" }, { VX_TYPE_COORDINATES2D, "COORD2D" },
        { AGO_TYPE_KEYPOINT_XYS, "XYS" }, { VX_TYPE_RECTANGLE, "RECT" }, { VX_TYPE_COORDINATES3D, "COORD3D" },
        { VX_TYPE_FLOAT32, "FLOAT32" }, { VX_TYPE_UINT8, "UINT8" }, { VX_TYPE_INT32, "INT32" } };
    for (auto &a : atypes)
        for (const char *ab : { "a", "b", "c" }) {
            vx_array arr = vxCreateArray(ctx, a.t, 2000);
            if (vxGetStatus((vx_reference)arr) != VX_SUCCESS) continue;
            fillArray(arr, a.t, 60, rng);
            P.add(std::string("arr:") + a.n + ":" + ab, (vx_reference)arr, 0, a.t);
        }

    // pyramids
    const struct { vx_size lv; vx_float32 sc; vx_uint32 w, h; vx_df_image f; const char *t; } pyrs[] = {
        { 4, VX_SCALE_PYRAMID_HALF, 64, 48, VX_DF_IMAGE_U8, "U8:half:a" }, { 4, VX_SCALE_PYRAMID_HALF, 64, 48, VX_DF_IMAGE_U8, "U8:half:b" },
        { 3, VX_SCALE_PYRAMID_ORB, 64, 48, VX_DF_IMAGE_U8, "U8:orb" }, { 4, VX_SCALE_PYRAMID_HALF, 64, 48, VX_DF_IMAGE_S16, "S16:half" },
        { 3, VX_SCALE_PYRAMID_HALF, 64, 48, VX_DF_IMAGE_S16, "S16:half3" }, { 3, VX_SCALE_PYRAMID_HALF, 32, 24, VX_DF_IMAGE_U8, "U8:32x24" },
        { 3, VX_SCALE_PYRAMID_HALF, 61, 37, VX_DF_IMAGE_U8, "U8:odd" } };
    for (auto &p : pyrs) {
        vx_pyramid pyr = vxCreatePyramid(ctx, p.lv, p.sc, p.w, p.h, p.f);
        if (vxGetStatus((vx_reference)pyr) != VX_SUCCESS) continue;
        for (vx_uint32 l = 0; l < p.lv; l++) { vx_image im = vxGetPyramidLevel(pyr, l); fillImage(im, rng); vxReleaseImage(&im); }
        P.add(std::string("pyr:") + p.t, (vx_reference)pyr, p.f);
    }

    // distributions, LUTs, thresholds, convolutions, matrices, remaps
    const struct { vx_size b; vx_int32 off; vx_uint32 r; const char *t; } dists[] = { { 256, 0, 256, "256a" }, { 256, 0, 256, "256b" },
        { 16, 0, 256, "16" }, { 10, 5, 200, "10" } };
    for (auto &d : dists) {
        vx_distribution dist = vxCreateDistribution(ctx, d.b, d.off, d.r);
        if (vxGetStatus((vx_reference)dist) != VX_SUCCESS) continue;
        std::vector<vx_uint32> v(d.b); for (auto &x : v) x = rng.below(500);
        vxCopyDistribution(dist, v.data(), VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        P.add(std::string("dist:") + d.t, (vx_reference)dist);
    }
    for (auto lt : { std::make_pair(VX_TYPE_UINT8, "U8a"), std::make_pair(VX_TYPE_UINT8, "U8b"), std::make_pair(VX_TYPE_INT16, "S16") }) {
        vx_size n = lt.first == VX_TYPE_UINT8 ? 256 : 65536;
        vx_lut lut = vxCreateLUT(ctx, lt.first, n);
        if (vxGetStatus((vx_reference)lut) != VX_SUCCESS) continue;
        std::vector<vx_uint8> v(n * (lt.first == VX_TYPE_UINT8 ? 1 : 2)); for (auto &x : v) x = (vx_uint8)rng.next();
        vxCopyLUT(lut, v.data(), VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        P.add(std::string("lut:") + lt.second, (vx_reference)lut, 0, lt.first);
    }
    const struct { vx_enum type; vx_df_image in, out; const char *t; } thrs[] = {
        { VX_THRESHOLD_TYPE_BINARY, VX_DF_IMAGE_U8, VX_DF_IMAGE_U8, "BINARY:U8" }, { VX_THRESHOLD_TYPE_RANGE, VX_DF_IMAGE_U8, VX_DF_IMAGE_U8, "RANGE:U8" },
        { VX_THRESHOLD_TYPE_BINARY, VX_DF_IMAGE_S16, VX_DF_IMAGE_U8, "BINARY:S16" }, { VX_THRESHOLD_TYPE_RANGE, VX_DF_IMAGE_S16, VX_DF_IMAGE_U8, "RANGE:S16" },
        { VX_THRESHOLD_TYPE_BINARY, VX_DF_IMAGE_U8, VX_DF_IMAGE_U1, "BINARY:U8U1" }, { VX_THRESHOLD_TYPE_RANGE, VX_DF_IMAGE_U8, VX_DF_IMAGE_U1, "RANGE:U8U1" } };
    for (auto &t : thrs) {
        vx_threshold th = vxCreateThresholdForImage(ctx, t.type, t.in, t.out);
        if (vxGetStatus((vx_reference)th) != VX_SUCCESS) continue;
        vx_pixel_value_t lo, hi, tv, fv; memset(&lo, 0, sizeof(lo)); memset(&hi, 0, sizeof(hi)); memset(&tv, 0, sizeof(tv)); memset(&fv, 0, sizeof(fv));
        lo.U8 = 40; hi.U8 = 180; lo.S16 = 40; hi.S16 = 180; tv.U8 = 255; fv.U8 = 0; tv.U1 = vx_true_e;
        if (t.type == VX_THRESHOLD_TYPE_BINARY) vxCopyThresholdValue(th, &lo, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        else vxCopyThresholdRange(th, &lo, &hi, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        vxCopyThresholdOutput(th, &tv, &fv, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        P.add(std::string("thr:") + t.t, (vx_reference)th);
    }
    const struct { vx_size c, r; vx_uint32 scale; const char *t; } convs[] = { { 3, 3, 16, "3x3" }, { 5, 5, 64, "5x5" }, { 7, 7, 1, "7x7" },
        { 3, 5, 8, "3x5" }, { 9, 9, 128, "9x9" }, { 3, 3, 1, "3x3s1" } };
    for (auto &c : convs) {
        vx_convolution cv = vxCreateConvolution(ctx, c.c, c.r);
        if (vxGetStatus((vx_reference)cv) != VX_SUCCESS) continue;
        std::vector<vx_int16> v(c.c * c.r); for (auto &x : v) x = (vx_int16)((vx_int32)rng.below(9) - 3);
        vxCopyConvolutionCoefficients(cv, v.data(), VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        vxSetConvolutionAttribute(cv, VX_CONVOLUTION_SCALE, &c.scale, sizeof(c.scale));
        P.add(std::string("conv:") + c.t, (vx_reference)cv);
    }
    const struct { vx_enum t; vx_size c, r; const char *n; } mats[] = { { VX_TYPE_FLOAT32, 2, 3, "F32:2x3" }, { VX_TYPE_FLOAT32, 3, 3, "F32:3x3" },
        { VX_TYPE_UINT8, 3, 3, "U8:3x3" }, { VX_TYPE_UINT8, 5, 5, "U8:5x5" }, { VX_TYPE_FLOAT32, 5, 5, "F32:5x5" }, { VX_TYPE_INT32, 3, 3, "S32:3x3" },
        { VX_TYPE_UINT8, 9, 9, "U8:9x9" }, { VX_TYPE_FLOAT32, 3, 5, "F32:3x5" } };
    for (auto &m : mats) {
        vx_matrix mx = vxCreateMatrix(ctx, m.t, m.c, m.r);
        if (vxGetStatus((vx_reference)mx) != VX_SUCCESS) continue;
        size_t es = m.t == VX_TYPE_UINT8 ? 1 : 4;
        std::vector<vx_uint8> v(m.c * m.r * es, 0);
        if (m.t == VX_TYPE_FLOAT32) {
            vx_float32 *f = (vx_float32 *)v.data();
            for (size_t i = 0; i < m.c * m.r; i++) f[i] = (vx_float32)rng.below(100) / 400.0f;
            if (m.c == 2 && m.r == 3) { f[0] = 0.9f; f[1] = 0.1f; f[2] = -0.1f; f[3] = 0.9f; f[4] = 2.0f; f[5] = 1.0f; }
            if (m.c == 3 && m.r == 3) { f[0] = 0.9f; f[1] = 0.05f; f[2] = 0.0001f; f[3] = -0.05f; f[4] = 0.9f; f[5] = 0.0002f; f[6] = 2.0f; f[7] = 1.0f; f[8] = 1.0f; }
        }
        else if (m.t == VX_TYPE_UINT8) { for (auto &x : v) x = rng.below(2) ? 255 : 0; v[v.size() / 2] = 255; }
        else { for (size_t i = 0; i < v.size(); i += 4) v[i] = (vx_uint8)rng.below(5); }
        vxCopyMatrix(mx, v.data(), VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        P.add(std::string("mat:") + m.n, (vx_reference)mx, 0, m.t);
    }
    const struct { vx_uint32 sw, sh, dw, dh; const char *t; } remaps[] = { { 64, 48, 64, 48, "64>64" }, { 32, 24, 64, 48, "32>64" },
        { 64, 48, 32, 24, "64>32" }, { 61, 37, 61, 37, "odd" } };
    for (auto &r : remaps) {
        vx_remap rm = vxCreateRemap(ctx, r.sw, r.sh, r.dw, r.dh);
        if (vxGetStatus((vx_reference)rm) != VX_SUCCESS) continue;
        std::vector<vx_coordinates2df_t> pts((size_t)r.dw * r.dh);
        for (vx_uint32 y = 0; y < r.dh; y++)
            for (vx_uint32 x = 0; x < r.dw; x++) {
                // mostly in range, some points outside the source to reach the border handling
                pts[(size_t)y * r.dw + x].x = (vx_float32)x * r.sw / r.dw + 0.37f + ((x % 13 == 0) ? -3.0f : 0.0f);
                pts[(size_t)y * r.dw + x].y = (vx_float32)y * r.sh / r.dh + 0.61f + ((y % 11 == 0) ? (vx_float32)r.sh : 0.0f);
            }
        vx_rectangle_t rect = { 0, 0, r.dw, r.dh };
        vxCopyRemapPatch(rm, &rect, r.dw * sizeof(vx_coordinates2df_t), pts.data(), VX_TYPE_COORDINATES2DF, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        P.add(std::string("remap:") + r.t, (vx_reference)rm);
    }

    // AGO-internal objects can only be created from a GDF description; the data-registry callback hands
    // them to the application
    P.reg_graph = vxCreateGraph(ctx);
    RegHolder rh;
    AgoGraphImportInfo info = {};
    std::string text =
        "data cs_a = ago-canny-stack:4096:p\n" "data cs_b = ago-canny-stack:4096:p\n" "data cs_s = ago-canny-stack:16:p\n"
        "data cs_l = ago-canny-stack:16384:p\n"
        "data msd_a = ago-meanstddev-data::p\n" "data msd_b = ago-meanstddev-data::p\n" "data msd_c = ago-meanstddev-data::p\n"
        "data mml_a = ago-minmaxloc-data::p\n" "data mml_b = ago-minmaxloc-data::p\n" "data mml_c = ago-minmaxloc-data::p\n"
        "data sm_h = ago-scale-matrix:0.5,0.5,0,0:p\n" "data sm_d = ago-scale-matrix:2,2,0,0:p\n" "data sm_1 = ago-scale-matrix:1,1,0,0:p\n"
        "data sm_o = ago-scale-matrix:0.75,0.6,0.1,0.2:p\n";
    info.text = (vx_char *)text.c_str();
    info.data_registry_callback_f = poolRegistry;
    info.data_registry_callback_obj = &rh;
    vx_status s = vxSetGraphAttribute(P.reg_graph, VX_GRAPH_ATTRIBUTE_AMD_IMPORT_FROM_TEXT, &info, sizeof(info));
    if (s != VX_SUCCESS) printf("  note: AGO-object pool import -> %d\n", (int)s);
    for (auto &kv : rh.refs) P.add("ago:" + kv.first, kv.second);
}

// ---------------------------------------------------------------------------------------------
// kernel signature and candidate ranking
struct Param { vx_enum type, dir, state; };
const int kVirtual = -1, kNull = -2;

// format codes used in AMD kernel names -> image formats, most likely first
std::vector<vx_df_image> codeFormats(const std::string &c)
{
    if (c == "U1") return { VX_DF_IMAGE_U1 };
    if (c == "U8" || c == "IUV" || c == "IU" || c == "IV" || c == "UV" || c == "Y" || c == "U" || c == "V") return { VX_DF_IMAGE_U8 };
    if (c == "U16" || c == "UV12") return { VX_DF_IMAGE_U16 };
    if (c == "S16") return { VX_DF_IMAGE_S16 };
    if (c == "U24" || c == "RGB") return { VX_DF_IMAGE_RGB };
    if (c == "U32") return { VX_DF_IMAGE_RGBX, VX_DF_IMAGE_UYVY, VX_DF_IMAGE_YUYV, VX_DF_IMAGE_U32 };
    if (c == "S32") return { VX_DF_IMAGE_S32 };
    if (c == "RGBX") return { VX_DF_IMAGE_RGBX };
    if (c == "UYVY") return { VX_DF_IMAGE_UYVY };
    if (c == "YUYV") return { VX_DF_IMAGE_YUYV };
    if (c == "IYUV") return { VX_DF_IMAGE_IYUV };
    if (c == "NV12") return { VX_DF_IMAGE_NV12 };
    if (c == "NV21") return { VX_DF_IMAGE_NV21 };
    if (c == "YUV4") return { VX_DF_IMAGE_YUV4 };
    if (c == "HG3") return { VX_DF_IMAGE_F32x3_AMD };
    if (c == "HVC") return { VX_DF_IMAGE_F32_AMD };
    if (c == "ANY") return { VX_DF_IMAGE_U8, VX_DF_IMAGE_S16, VX_DF_IMAGE_F32_AMD };
    return {};   // DATA, XY, XYS: not images
}
bool decompose(const std::string &tok, std::vector<std::string> &codes)
{
    static const char *known[] = { "RGBX", "RGB", "UYVY", "YUYV", "IYUV", "NV12", "NV21", "YUV4", "UV12", "IUV", "IU", "IV", "UV",
        "U16", "U24", "U32", "S16", "S32", "U1", "U8", "HG3", "HVC", "XYS", "XY", "DATA", "ANY", "Y", "U", "V" };
    codes.clear();
    size_t p = 0;
    while (p < tok.size()) {
        bool hit = false;
        for (const char *k : known) {
            size_t n = strlen(k);
            if (tok.compare(p, n, k) == 0) { codes.push_back(k); p += n; hit = true; break; }
        }
        if (!hit) return false;
    }
    return !codes.empty();
}

struct Candidates { std::vector<int> c; };   // pool indices, kVirtual or kNull

std::vector<Candidates> rankCandidates(const Pool &P, const std::string &kname, const std::vector<Param> &sig)
{
    // name hints: com.amd.openvx.<Op>_<outputs>_<inputs>_...
    std::vector<std::vector<vx_df_image>> inHints;
    if (kname.rfind("com.amd.openvx.", 0) == 0) {
        std::string rest = kname.substr(15);
        std::vector<std::string> toks; size_t a = 0, b;
        while ((b = rest.find('_', a)) != std::string::npos) { toks.push_back(rest.substr(a, b - a)); a = b + 1; }
        toks.push_back(rest.substr(a));
        int seen = 0; std::vector<std::string> codes;
        for (size_t i = 1; i < toks.size(); i++) {
            if (!decompose(toks[i], codes)) continue;
            if (++seen == 2) { for (auto &c : codes) { auto f = codeFormats(c); if (!f.empty()) inHints.push_back(f); } break; }
        }
    }
    const vx_df_image defOrder[] = { VX_DF_IMAGE_U8, VX_DF_IMAGE_S16, VX_DF_IMAGE_U1, VX_DF_IMAGE_RGB, VX_DF_IMAGE_RGBX, VX_DF_IMAGE_U16,
        VX_DF_IMAGE_U32, VX_DF_IMAGE_S32, VX_DF_IMAGE_UYVY, VX_DF_IMAGE_YUYV, VX_DF_IMAGE_IYUV, VX_DF_IMAGE_NV12, VX_DF_IMAGE_NV21,
        VX_DF_IMAGE_YUV4, VX_DF_IMAGE_F32_AMD, VX_DF_IMAGE_F32x3_AMD };
    std::vector<Candidates> out(sig.size());
    size_t inImg = 0;
    for (size_t i = 0; i < sig.size(); i++) {
        const Param &p = sig[i];
        std::vector<int> &c = out[i].c;
        bool output = (p.dir == VX_OUTPUT);
        if (p.type == VX_TYPE_IMAGE) {
            if (output) c.push_back(kVirtual);
            std::vector<vx_df_image> order;
            if (!output && inImg < inHints.size()) order = inHints[inImg];
            if (!output) inImg++;
            for (vx_df_image f : defOrder) if (std::find(order.begin(), order.end(), f) == order.end()) order.push_back(f);
            for (vx_df_image f : order)
                for (size_t k = 0; k < P.items.size(); k++)
                    if (P.items[k].type == VX_TYPE_IMAGE && P.items[k].fmt == f) c.push_back((int)k);
        }
        else if (p.type == VX_TYPE_REFERENCE) {
            for (size_t k = 0; k < P.items.size(); k++) c.push_back((int)k);
        }
        else {
            if (output && p.type == VX_TYPE_ARRAY) c.push_back(kVirtual);
            for (size_t k = 0; k < P.items.size(); k++) if (P.items[k].type == p.type) c.push_back((int)k);
        }
        if (p.state == VX_PARAMETER_STATE_OPTIONAL) c.insert(c.begin() + (c.empty() ? 0 : 1), kNull);
        if (c.empty()) c.push_back(kNull);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// one evaluation: build a one-node graph, verify, and process it when it verifies
enum EvalResult { EVAL_VERIFY_FAILED, EVAL_PROCESSED, EVAL_PROCESS_FAILED, EVAL_NODE_FAILED };

EvalResult evaluate(vx_context ctx, vx_kernel kernel, const Pool &P, const std::vector<Param> &sig,
                    const std::vector<Candidates> &cand, const std::vector<int> &rank, vx_uint32 flags, bool process)
{
    vx_graph g = vxCreateGraph(ctx);
    vxSetGraphAttribute(g, VX_GRAPH_ATTRIBUTE_AMD_OPTIMIZER_FLAGS, &flags, sizeof(flags));
    vx_node node = vxCreateGenericNode(g, kernel);
    if (vxGetStatus((vx_reference)node) != VX_SUCCESS) { vxReleaseGraph(&g); return EVAL_NODE_FAILED; }
    std::vector<vx_reference> virt;
    for (size_t i = 0; i < sig.size(); i++) {
        int c = cand[i].c[rank[i]];
        vx_reference r = nullptr;
        if (c == kVirtual) {
            if (sig[i].type == VX_TYPE_IMAGE) r = (vx_reference)vxCreateVirtualImage(g, 0, 0, VX_DF_IMAGE_VIRT);
            else r = (vx_reference)vxCreateVirtualArray(g, 0, 0);
            virt.push_back(r);
        }
        else if (c >= 0) r = P.items[c].ref;
        if (r) vxSetParameterByIndex(node, (vx_uint32)i, r);
    }
    EvalResult res = EVAL_VERIFY_FAILED;
    if (vxVerifyGraph(g) == VX_SUCCESS) {
        res = EVAL_PROCESSED;
        if (process && vxProcessGraph(g) != VX_SUCCESS) res = EVAL_PROCESS_FAILED;
    }
    vxReleaseNode(&node);
    for (vx_reference &r : virt) vxReleaseReference(&r);
    vxReleaseGraph(&g);
    return res;
}

std::string describe(const std::string &kname, const Pool &P, const std::vector<Candidates> &cand, const std::vector<int> &rank)
{
    std::string d = kname + " |";
    for (size_t i = 0; i < rank.size(); i++) {
        int c = cand[i].c[rank[i]];
        d += " " + (c == kVirtual ? std::string("virtual") : c == kNull ? std::string("null") : P.items[c].tag);
    }
    return d;
}

std::set<std::pair<int, int>> g_skip;   // (kernel, attempt) pairs that crashed in an earlier child

// Known library bugs: configurations that crash the CPU implementation. They are skipped (and counted)
// so the rest of the run can collect coverage; CE_FUZZ_STRICT=1 runs them anyway.
//  - aligned SSE loads (_mm_load_si128) on unaligned source rows: an ROI input (x offset 2) makes the
//    row pointers unaligned. Reachable from the standard API, e.g. vxColorConvertNode(UYVY ROI -> RGBX)
//    and vxSobel3x3Node + vxMagnitudeNode on an ROI image.
struct KnownBug { const char *kernel, *config, *what; bool (*match)(const std::string &desc); };
// weighted_average: the CPU kernel crashes when the two inputs differ in size (the validator does not check)
// and when both inputs are the same image (the second vxMapImagePatch of the same image fails and the kernel
// ignores the failure). desc: "<kernel> | tag tag ...", image tags are "img:<fmt>:<variant>".
// the two inputs are parameters in0 and in1; describe() gives "<kernel> | <tag of param 0> <tag of param 1> ..."
// parameter tags of a description, by parameter index ("[no-divide]" is not a parameter)
std::vector<std::string> descTags(const std::string &d)
{
    std::vector<std::string> tags;
    size_t bar = d.find(" |");
    for (size_t p = (bar == std::string::npos) ? d.size() : bar + 2; p < d.size(); ) {
        while (p < d.size() && d[p] == ' ') p++;
        size_t e = d.find(' ', p);
        if (e == std::string::npos) e = d.size();
        if (e > p && d[p] != '[') tags.push_back(d.substr(p, e - p));
        p = e;
    }
    return tags;
}
bool weightedAverageBadInputsAt(const std::string &d, size_t in0, size_t in1)
{
    std::vector<std::string> tags = descTags(d);
    if (tags.size() <= std::max(in0, in1)) return false;
    const std::string &a = tags[in0], &b = tags[in1];
    if (a.rfind("img:", 0) != 0 || b.rfind("img:", 0) != 0) return false;   // virtual / null: nothing to compare
    if (a == b) return true;                                   // same object twice
    auto size = [](std::string t) {                            // "img:U008:64x48a" -> "64x48"
        t = t.substr(t.rfind(':') + 1);
        if (t == "64x48a" || t == "64x48b") return std::string("64x48");
        if (t == "roi" || t == "roib") return std::string("roi");
        return t;
    };
    return size(a) != size(b);
}
// org.khronos.openvx.weighted_average: (in1, alpha, in2, out), ATYPE_ISII -> parameters 0 and 2 are the inputs
bool weightedAverageBadInputs(const std::string &d) { return weightedAverageBadInputsAt(d, 0, 2); }
// com.amd.openvx.WeightedAverage_U8_U8_U8: (out, in1, alpha, in2), ATYPE_IISI -> parameters 1 and 3 are the inputs
bool weightedAverageInternalBadInputs(const std::string &d) { return weightedAverageBadInputsAt(d, 1, 3); }
// canny stack: the kernels push one entry per edge pixel without checking the stack capacity, so a stack
// smaller than the image overflows. desc tags: "ago:cs_s" (16 entries), "ago:cs_a"/"ago:cs_b" (4096),
// "ago:cs_l" (16384); image tags end in the size variant.
bool cannyStackTooSmall(const std::string &d)
{
    size_t cap = 0;
    if (d.find("ago:cs_s") != std::string::npos) cap = 16;
    else if (d.find("ago:cs_a") != std::string::npos || d.find("ago:cs_b") != std::string::npos) cap = 4096;
    else if (d.find("ago:cs_l") != std::string::npos) cap = 16384;
    else return false;
    size_t pixels = 0;
    for (size_t p = d.find(" img:"); p != std::string::npos; p = d.find(" img:", p + 1)) {
        size_t e = d.find(' ', p + 1);
        std::string t = d.substr(p + 1, e == std::string::npos ? std::string::npos : e - p - 1);
        std::string v = t.substr(t.rfind(':') + 1);
        size_t n = (v == "128x96") ? 128 * 96 : (v == "32x24") ? 32 * 24 : 64 * 48;   // 64x48a/b, odd, roi and uniform are <= 64x48
        pixels = std::max(pixels, n);
    }
    if (d.find("| virtual") != std::string::npos || d.find(" virtual ") != std::string::npos)
        pixels = std::max(pixels, (size_t)128 * 96);   // a virtual output takes the input size, which may be the large image
    return cap < pixels;
}

const KnownBug kKnownBugs[] = {
    { "ColorConvert_RGBX_UYVY", ":roi", "aligned SSE load on an unaligned ROI row (HafCpu_ColorConvert_RGBX_UYVY)" },
    { "ColorConvert_RGBX_YUYV", ":roi", "aligned SSE load on an unaligned ROI row (HafCpu_ColorConvert_RGBX_YUYV)" },
    { "ColorConvert_IYUV_RGBX", ":roi", "aligned SSE load on an unaligned ROI row (HafCpu_ColorConvert_IYUV_RGBX)" },
    { "ColorConvert_NV12_RGBX", ":roi", "aligned SSE load on an unaligned ROI row (HafCpu_ColorConvert_NV12_RGBX)" },
    { "SobelMagnitude_S16_U8_3x3", ":roi", "aligned SSE load on an unaligned ROI row (HafCpu_SobelMagnitude_S16_U8_3x3)" },
    { "SobelMagnitudePhase_S16U8_U8_3x3", ":roi", "aligned SSE load on an unaligned ROI row (HafCpu_SobelMagnitudePhase_S16U8_U8_3x3)" },
    { "ScaleGaussianOrb_U8_U8_5x5", ":roi", "crash on an ROI input (HafCpu_ScaleGaussianOrb_U8_U8_5x5)" },
    { "Threshold_U1_U8_", ":roi", "crash on an ROI input with a U1 output (HafCpu_Threshold_U1_U8_*)" },
    { "ThresholdNot_U1_U8_", ":roi", "crash on an ROI input with a U1 output (HafCpu_ThresholdNot_U1_U8_*)" },
    { "ChannelCopy_U1_U8", ":roi", "crash on an ROI input with a U1 output (HafCpu_ChannelCopy_U1_U8)" },
    { "Lut_S16_S16", "lut:U8", "validator accepts a 256-entry U8 LUT; the S16 kernel reads 65536 entries" },
    { "weighted_average", "img:U008", "CPU crash when the inputs differ in size (not validated) or are the same image (second map fails, failure ignored); both reachable through vxWeightedAverageNode; ROCm/MIVisionX#1944", weightedAverageBadInputs },
    { "WeightedAverage_U8_U8_U8", "img:U008", "same as weighted_average", weightedAverageInternalBadInputs },
    { "CannyEdgeTrace_U8_U8XY", ":roi", "crash with an ROI image and a canny stack produced for another image (internal kernel only; vxCannyEdgeDetectorNode on an ROI works)" },
    { "Not_U1_U8", ":roi", "crash on an ROI input with a U1 output (HafCpu_Not_U1_U8)" },
    { "SuppThreshold_U8XY", "ago:cs_", "heap overflow: the canny stack capacity is not checked (HafCpu_CannySobelSuppThreshold_U8XY_* and HafCpu_CannySuppThreshold_U8XY_*, ago_haf_cpu_canny.cpp:559); skipped when the stack is smaller than the image", cannyStackTooSmall },
    { "Not_U1_U1", "img:U001", "heap overflow: HafCpu_Not_U1_U1 stores 2 bytes per 2 pixels, i.e. width bytes into a width/8-byte row" },
};
// configurations that verify but for which vxProcessGraph returns an error (the library reports it; nothing crashes).
// Any other processing failure is a test failure.
bool paramIsNot(const std::string &d, size_t i, const char *prefix)
{
    std::vector<std::string> tags = descTags(d);
    return i < tags.size() && tags[i].rfind(prefix, 0) != 0;
}
// non_linear_filter: (function, input, mask, output); the mask is parameter 2
bool nonLinearMaskNotU8(const std::string &d) { return paramIsNot(d, 2, "mat:U8:"); }
// LinearFilter_ANY_ANY: (output, input, matrix); only U8 -> U8 and U8 -> S16 are executed on the CPU
bool linearFilterNotImplemented(const std::string &d)
{
    return paramIsNot(d, 1, "img:U008:") || (paramIsNot(d, 0, "img:U008:") && paramIsNot(d, 0, "img:S016:") && paramIsNot(d, 0, "virtual"));
}
const KnownBug kKnownProcessFailures[] = {
    { "org.khronos.openvx.non_linear_filter", "", "the validator accepts a mask matrix that is not VX_TYPE_UINT8; HafCpu_NonLinearFilter_DATA_DATADATA rejects it at execution", nonLinearMaskNotU8 },
    { "com.amd.openvx.NonLinearFilter_DATA_DATA_DATA", "", "registered parameter types (image, matrix, image, scalar) do not match what the kernel reads (image, scalar, image, matrix); only the divide of non_linear_filter, which passes the latter order, works" },
    { "com.amd.openvx.LinearFilter_ANY_ANY", "", "CPU execution is implemented for U8 -> U8 and U8 -> S16 only (\"TBD: not implemented yet\")", linearFilterNotImplemented },
    { "com.amd.openvx.CannySobelSuppThreshold_U8XY_U8_5x5_", "", "no CPU implementation (HafCpu stub returns AGO_ERROR_HAFCPU_NOT_IMPLEMENTED)" },
    { "com.amd.openvx.CannySobelSuppThreshold_U8XY_U8_7x7_", "", "no CPU implementation (HafCpu stub returns AGO_ERROR_HAFCPU_NOT_IMPLEMENTED)" },
};
const KnownBug *knownProcessFailure(const std::string &kname, const std::string &desc)
{
    for (const KnownBug &b : kKnownProcessFailures)
        if (kname.rfind(b.kernel, 0) == 0 && (!b.match || b.match(desc))) return &b;
    return nullptr;
}
bool g_strict = false;
const KnownBug *knownBug(const std::string &kname, const std::string &desc)
{
    if (g_strict) return nullptr;
    for (const KnownBug &b : kKnownBugs)
        if (kname.find(b.kernel) != std::string::npos && desc.find(b.config) != std::string::npos && (!b.match || b.match(desc))) return &b;
    return nullptr;
}

void fuzzKernel(vx_context ctx, const Pool &P, int kidx, int budget)
{
    KernelResult &R = g_sh->k[kidx];
    vx_kernel kernel = vxGetKernelByName(ctx, R.name);
    if (vxGetStatus((vx_reference)kernel) != VX_SUCCESS) return;
    vx_uint32 np = 0;
    vxQueryKernel(kernel, VX_KERNEL_PARAMETERS, &np, sizeof(np));
    std::vector<Param> sig(np);
    for (vx_uint32 i = 0; i < np; i++) {
        vx_parameter p = vxGetKernelParameterByIndex(kernel, i);
        vxQueryParameter(p, VX_PARAMETER_TYPE, &sig[i].type, sizeof(vx_enum));
        vxQueryParameter(p, VX_PARAMETER_DIRECTION, &sig[i].dir, sizeof(vx_enum));
        vxQueryParameter(p, VX_PARAMETER_STATE, &sig[i].state, sizeof(vx_enum));
        vxReleaseParameter(&p);
    }
    std::string kname = R.name;
    std::vector<Candidates> cand = rankCandidates(P, kname, sig);
    bool standard = kname.rfind("org.khronos.", 0) == 0;
    Lcg rng(hashName(R.name));
    int attempt = 0;
    auto run = [&](const std::vector<int> &rank, vx_uint32 flags, bool process) -> EvalResult {
        int a = attempt++;
        if (g_skip.count({ kidx, a })) return EVAL_NODE_FAILED;
        std::string d = describe(kname, P, cand, rank) + (flags == kFlagsNoDivide ? " [no-divide]" : "");
        if (process && knownBug(kname, d)) { g_sh->known_skipped++; return EVAL_NODE_FAILED; }
        snprintf(g_sh->cur_desc, sizeof(g_sh->cur_desc), "%s", d.c_str());
        if (g_trace) { printf("TRACE #%d.%d %s\n", kidx, a, d.c_str()); fflush(stdout); }
        // a crash is attributed to this attempt only while it is being evaluated
        g_sh->cur_attempt = a; g_sh->last_kernel = kidx; g_sh->cur_kernel = kidx;
        EvalResult r = evaluate(ctx, kernel, P, sig, cand, rank, flags, process);
        g_sh->cur_kernel = -1;
        R.tried++;
        if (r == EVAL_PROCESSED || r == EVAL_PROCESS_FAILED) R.verified++;
        if (r == EVAL_PROCESSED && process) R.processed++;
        if (r == EVAL_PROCESS_FAILED) {
            R.process_failed++;
            if (knownProcessFailure(kname, d)) R.known_process_failed++;
            else if (!R.pfail_desc[0]) snprintf(R.pfail_desc, sizeof(R.pfail_desc), "%s", d.c_str());
            if (g_trace) { printf("TRACE #%d.%d process failed\n", kidx, a); fflush(stdout); }
        }
        return r;
    };

    // best-first search over rank vectors (sum of ranks), until the first configuration verifies
    std::vector<int> found;
    {
        typedef std::pair<int, std::vector<int>> Item;
        auto cmp = [](const Item &a, const Item &b) { return a.first > b.first; };
        std::priority_queue<Item, std::vector<Item>, decltype(cmp)> pq(cmp);
        std::set<std::vector<int>> seen;
        std::vector<int> r0(np, 0);
        pq.push({ 0, r0 }); seen.insert(r0);
        int tries = 0;
        while (!pq.empty() && tries < budget) {
            Item it = pq.top(); pq.pop();
            tries++;
            EvalResult r = run(it.second, kFlagsNormal, true);
            if (r == EVAL_PROCESSED || r == EVAL_PROCESS_FAILED) { found = it.second; break; }
            for (vx_uint32 i = 0; i < np; i++) {
                std::vector<int> n = it.second;
                if (++n[i] >= (int)cand[i].c.size()) continue;
                if (seen.insert(n).second) pq.push({ it.first + 1, n });
            }
        }
    }
    // neighbourhood of the configuration that verified: every parameter is swapped for a sample of its
    // other candidates (same format at other sizes/ROI first, then other formats/values)
    if (!found.empty()) {
        for (vx_uint32 i = 0; i < np; i++) {
            int n = (int)cand[i].c.size();
            std::vector<int> picks;
            for (int k = 1; k <= 6 && found[i] + k < n; k++) picks.push_back(found[i] + k);
            for (int k = 0; k < 4 && n > 1; k++) picks.push_back((int)rng.below((vx_uint32)n));
            for (int v : picks) {
                if (v == found[i]) continue;
                std::vector<int> r = found; r[i] = v;
                run(r, kFlagsNormal, true);
            }
        }
        // a few random multi-parameter mutations
        for (int t = 0; t < 8; t++) {
            std::vector<int> r = found;
            for (int m = 0; m < 2; m++) { vx_uint32 i = rng.below(np); r[i] = (int)rng.below((vx_uint32)cand[i].c.size()); }
            run(r, kFlagsNormal, true);
        }
    }
    // standard kernels again with the divide step disabled: the org.khronos.openvx node itself is validated,
    // initialized and queried for its targets (it has no CPU implementation, so it is not processed)
    if (standard) {
        std::vector<int> base = found.empty() ? std::vector<int>(np, 0) : found;
        run(base, kFlagsNoDivide, false);
        for (vx_uint32 i = 0; i < np; i++)
            for (int k = 0; k < 3; k++) {
                std::vector<int> r = base; r[i] = (int)rng.below((vx_uint32)cand[i].c.size());
                run(r, kFlagsNoDivide, false);
            }
    }
    vxReleaseKernel(&kernel);
}

// exit() rather than _exit() so the coverage profile is written; exit() can deadlock if the alarm interrupted the
// child while it held a malloc or HIP runtime lock, so a second alarm (or signal) leaves with _exit()
volatile sig_atomic_t g_timing_out = 0;
void sigalrmHandler(int)
{
    if (g_timing_out) _exit(7);
    g_timing_out = 1;
    alarm(15);
    exit(7);
}

// child: fuzz kernels [begin, end)
void childFuzz(int begin, int end, int budget)
{
    ceInstallHandler(SIGALRM, sigalrmHandler);
    alarm(900);
    vx_context ctx = ceCreateContext();
    {
        Pool P; P.ctx = ctx;
        buildPool(P);
        for (int k = begin; k < end; k++) fuzzKernel(ctx, P, k, budget);
    }
    vxReleaseContext(&ctx);
    fflush(stdout);
    exit(0);
}

} // namespace

void section_kernel_fuzz()
{
    g_sh = (Shared *)mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    CHECK(g_sh != MAP_FAILED, "mmap of the shared result table");
    if (g_sh == MAP_FAILED) return;
    memset(g_sh, 0, sizeof(Shared));
    const char *filter = getenv("CE_FUZZ_KERNELS");
    g_trace = getenv("CE_FUZZ_TRACE") && atoi(getenv("CE_FUZZ_TRACE")) > 0;
    g_strict = getenv("CE_FUZZ_STRICT") && atoi(getenv("CE_FUZZ_STRICT")) > 0;
    int budget = getenv("CE_FUZZ_BUDGET") ? atoi(getenv("CE_FUZZ_BUDGET")) : 96;

    // enumerate the kernels in a child, so the parent never creates OpenVX/HIP state before forking
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        vx_context ctx = ceCreateContext();
        vx_uint32 n = 0;
        vxQueryContext(ctx, VX_CONTEXT_UNIQUE_KERNELS, &n, sizeof(n));
        std::vector<vx_kernel_info_t> table(n);
        if (n) vxQueryContext(ctx, VX_CONTEXT_UNIQUE_KERNEL_TABLE, table.data(), n * sizeof(vx_kernel_info_t));
        for (vx_uint32 i = 0; i < n && g_sh->nk < kMaxKernels; i++) {
            if (filter && !strstr(table[i].name, filter)) continue;
            snprintf(g_sh->k[g_sh->nk++].name, VX_MAX_KERNEL_NAME, "%s", table[i].name);
        }
        vxReleaseContext(&ctx);
        exit(0);
    }
    int st = 0; waitpid(pid, &st, 0);
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0, "kernel enumeration child exited normally (status 0x%x)", st);
    CHECK(g_sh->nk > (filter ? 0 : 300), "kernel enumeration found %d kernels", g_sh->nk);
    printf("  fuzzing %d kernels, budget %d per kernel\n", g_sh->nk, budget); fflush(stdout);

    const int chunk = getenv("CE_FUZZ_CHUNK") ? std::max(1, atoi(getenv("CE_FUZZ_CHUNK"))) : 8;
    int pos = 0, last = g_sh->nk, crashes = 0;
    if (getenv("CE_FUZZ_RANGE")) sscanf(getenv("CE_FUZZ_RANGE"), "%d:%d", &pos, &last);
    last = std::min(last, g_sh->nk);
    while (pos < last && crashes < 256) {
        int end = std::min(pos + chunk, last);
        g_sh->cur_kernel = -1; g_sh->last_kernel = -1;
        fflush(stdout);
        pid = fork();
        if (pid == 0) childFuzz(pos, end, budget);
        st = 0; waitpid(pid, &st, 0);
        if (WIFEXITED(st) && WEXITSTATUS(st) == 0) { pos = end; continue; }
        crashes++;
        int k = g_sh->cur_kernel, a = g_sh->cur_attempt;
        const char *why = WIFSIGNALED(st) ? strsignal(WTERMSIG(st)) : (WIFEXITED(st) && WEXITSTATUS(st) == 7) ? "timeout" : "abnormal exit";
        if (k >= 0) CHECK(false, "library %s in kernel #%d attempt %d: %s", why, k, a, g_sh->cur_desc);
        else if (g_sh->last_kernel < 0) CHECK(false, "library %s in kernels #%d-#%d before the first attempt", why, pos, end - 1);
        else CHECK(false, "library %s in kernels #%d-#%d outside an attempt (last attempt: kernel #%d attempt %d)",
                   why, pos, end - 1, g_sh->last_kernel, a);
        if (k < 0) { pos = end; continue; }     // failure outside an attempt: give up on this chunk only
        g_sh->k[k].crashed++;
        g_skip.insert({ k, a });                // rerun the chunk without that configuration
        // results of the crashed child for this chunk are recounted by the rerun
        for (int i = pos; i < end; i++) { KernelResult &R = g_sh->k[i]; R.tried = R.verified = R.processed = R.process_failed = R.known_process_failed = 0; R.pfail_desc[0] = 0; }
    }

    int never = 0, verified = 0, tried = 0, processed = 0;
    for (int i = 0; i < g_sh->nk; i++) {
        KernelResult &R = g_sh->k[i];
        tried += R.tried; processed += R.processed;
        if (R.verified) verified++; else never++;
    }
    printf("  kernels: %d, verified at least once: %d, never verified: %d; graphs built: %d, processed: %d\n",
           g_sh->nk, verified, never, tried, processed);
    printf("  configurations skipped because of known library bugs: %d (CE_FUZZ_STRICT=1 runs them)\n", g_sh->known_skipped);
    if (!g_strict) for (const KnownBug &b : kKnownBugs) printf("    known bug: %s with %s: %s\n", b.kernel, b.config, b.what);
    for (const KnownBug &b : kKnownProcessFailures) printf("    known processing failure: %s: %s\n", b.kernel, b.what);
    bool list = getenv("CE_FUZZ_LIST") && atoi(getenv("CE_FUZZ_LIST")) > 0;
    int pfail_kernels = 0;
    for (int i = 0; i < g_sh->nk; i++) {
        KernelResult &R = g_sh->k[i];
        bool unexpected = R.process_failed > R.known_process_failed;
        if (list || !R.verified || R.process_failed)
            printf("  %-6s %-70s tried %4d verified %4d processed %4d process-failed %3d (known %3d) crashed %d\n",
                   !R.verified ? "NEVER" : unexpected ? "PFAIL" : R.process_failed ? "KNOWN" : "ok", R.name,
                   R.tried, R.verified, R.processed, R.process_failed, R.known_process_failed, R.crashed);
        // a configuration that verifies must also process, unless kKnownProcessFailures lists it
        if (unexpected) {
            pfail_kernels++;
            CHECK(false, "vxProcessGraph failed for %d configuration(s) of %s, e.g. %s",
                  R.process_failed - R.known_process_failed, R.name, R.pfail_desc);
        }
    }
    if (!pfail_kernels) CHECK(true, "every verified configuration processed or is a known processing failure");
    fflush(stdout);
    munmap(g_sh, sizeof(Shared));
    g_sh = nullptr;
}
