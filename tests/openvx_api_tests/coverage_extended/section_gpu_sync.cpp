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

// section gpu_sync: host <-> device data movement.
// Every graph is built three times with the node targets pinned: all CPU (the reference), mixed (alternating
// CPU and GPU nodes, so data produced on one device is consumed on the other), and all GPU. Each graph is
// processed several times and the objects it reads are changed from the host between runs (image ROI patches,
// LUT, matrix, convolution, remap, threshold, tensor, array), so the copy-in, copy-out and "dirty" tracking in
// agoExecuteGraph, agoDataSyncFromGpuToCpu and agoGpuHipDataInputSync/OutputAtomicSync are exercised.
// GPU and mixed results must match the CPU results bit for bit.
// Without a GPU (no HIP/OpenCL backend), the GPU target is rejected and the graphs simply run on the CPU.
#include "coverage_extended.h"
#include <cstdint>

namespace {

const vx_uint32 W = 64, H = 48;
enum Mode { M_CPU = 0, M_MIXED = 1, M_GPU = 2 };
const char *kModeName[] = { "cpu", "mixed", "gpu" };
bool g_gpuAvailable = false;

// pin a node to a device; in mixed mode the caller says which side this node goes to
void pin(vx_node n, Mode m, bool gpuSideInMixed)
{
    bool gpu = (m == M_GPU) || (m == M_MIXED && gpuSideInMixed);
    vxSetNodeTarget(n, VX_TARGET_STRING, gpu ? "gpu" : "cpu");
}

// AGO accepts only UNDEFINED borders on the 3x3 filters and custom convolution, and only CONSTANT on warp/remap.
// Warp/remap nodes get a constant border; with undefined borders elsewhere, results are compared on an interior
// window (kMargin pixels from every edge), and warp/remap displacements are kept to at most 2 pixels.
const vx_uint32 kMargin = 8;

void setConstantBorder(vx_node n)
{
    vx_border_t b = { VX_BORDER_CONSTANT, { { 0 } } };
    b.constant_value.U8 = 9;
    vxSetNodeAttribute(n, VX_NODE_BORDER, &b, sizeof(b));
}

uint64_t fnv(const void *p, size_t n, uint64_t h = 1469598103934665603ull)
{
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

// hash of the interior window of a U8 image
uint64_t interiorHash(vx_image img)
{
    vx_uint32 w = 0, h = 0;
    vxQueryImage(img, VX_IMAGE_WIDTH, &w, sizeof(w));
    vxQueryImage(img, VX_IMAGE_HEIGHT, &h, sizeof(h));
    vx_rectangle_t r = { kMargin, kMargin, w - kMargin, h - kMargin };
    vx_map_id id; vx_imagepatch_addressing_t a; void *ptr = nullptr;
    if (vxMapImagePatch(img, &r, 0, &id, &a, &ptr, VX_READ_ONLY, VX_MEMORY_TYPE_HOST, VX_NOGAP_X) != VX_SUCCESS) return 0;
    uint64_t hash = 1469598103934665603ull;
    for (vx_uint32 y = 0; y < a.dim_y; y++)
        hash = fnv((vx_uint8 *)ptr + (size_t)y * a.stride_y, a.dim_x, hash);
    vxUnmapImagePatch(img, id);
    return hash;
}

uint64_t imageHash(vx_image img)
{
    vx_uint32 w = 0, h = 0; vx_df_image f = 0;
    vxQueryImage(img, VX_IMAGE_WIDTH, &w, sizeof(w));
    vxQueryImage(img, VX_IMAGE_HEIGHT, &h, sizeof(h));
    vxQueryImage(img, VX_IMAGE_FORMAT, &f, sizeof(f));
    vx_size planes = 0;
    vxQueryImage(img, VX_IMAGE_PLANES, &planes, sizeof(planes));
    uint64_t hash = 1469598103934665603ull;
    for (vx_uint32 p = 0; p < planes; p++) {
        vx_rectangle_t r = { 0, 0, w, h };
        vx_map_id id; vx_imagepatch_addressing_t a; void *ptr = nullptr;
        if (vxMapImagePatch(img, &r, p, &id, &a, &ptr, VX_READ_ONLY, VX_MEMORY_TYPE_HOST, VX_NOGAP_X) != VX_SUCCESS) return 0;
        for (vx_uint32 y = 0; y < a.dim_y; y += a.step_y)
            hash = fnv((vx_uint8 *)ptr + (size_t)(y / a.step_y) * a.stride_y, (size_t)(a.dim_x / a.step_x) * a.stride_x, hash);
        vxUnmapImagePatch(img, id);
    }
    return hash;
}

void fillImage(vx_image img, vx_uint32 seed, const vx_rectangle_t *rect = nullptr)
{
    vx_uint32 w = 0, h = 0;
    vxQueryImage(img, VX_IMAGE_WIDTH, &w, sizeof(w));
    vxQueryImage(img, VX_IMAGE_HEIGHT, &h, sizeof(h));
    vx_rectangle_t r = rect ? *rect : vx_rectangle_t{ 0, 0, w, h };
    vx_map_id id; vx_imagepatch_addressing_t a; void *ptr = nullptr;
    if (vxMapImagePatch(img, &r, 0, &id, &a, &ptr, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST, VX_NOGAP_X) != VX_SUCCESS) return;
    for (vx_uint32 y = 0; y < a.dim_y; y++) {
        vx_uint8 *row = (vx_uint8 *)ptr + (size_t)y * a.stride_y;
        for (vx_uint32 x = 0; x < a.dim_x * a.stride_x; x++)
            row[x] = (vx_uint8)((x * 7 + y * 13 + seed * 29 + ((x * y) >> 3)) & 0xFF);
    }
    vxUnmapImagePatch(img, id);
}

// ---------------- user kernels (CPU only) ----------------

// ce.sync.make: input image -> output LUT, matrix, convolution, remap, tensor; contents depend on the input pixel (0,0)
// (no convolution output: neither vxSetMetaFormatFromReference nor vxSetMetaFormatAttribute support convolutions)
enum { MK_IN, MK_LUT, MK_MAT, MK_REMAP, MK_TENSOR, MK_COUNT };

vx_status VX_CALLBACK makeValidate(vx_node, const vx_reference p[], vx_uint32 num, vx_meta_format m[])
{
    for (vx_uint32 i = 1; i < num; i++) {
        if (i == MK_TENSOR) {
            vx_size nd = 0, dims[4] = { 0 }; vx_enum dt = 0; vx_int8 fp = 0;
            vxQueryTensor((vx_tensor)p[i], VX_TENSOR_NUMBER_OF_DIMS, &nd, sizeof(nd));
            vxQueryTensor((vx_tensor)p[i], VX_TENSOR_DIMS, dims, nd * sizeof(vx_size));
            vxQueryTensor((vx_tensor)p[i], VX_TENSOR_DATA_TYPE, &dt, sizeof(dt));
            vxQueryTensor((vx_tensor)p[i], VX_TENSOR_FIXED_POINT_POSITION, &fp, sizeof(fp));
            vxSetMetaFormatAttribute(m[i], VX_TENSOR_NUMBER_OF_DIMS, &nd, sizeof(nd));
            vxSetMetaFormatAttribute(m[i], VX_TENSOR_DIMS, dims, nd * sizeof(vx_size));
            vxSetMetaFormatAttribute(m[i], VX_TENSOR_DATA_TYPE, &dt, sizeof(dt));
            vxSetMetaFormatAttribute(m[i], VX_TENSOR_FIXED_POINT_POSITION, &fp, sizeof(fp));
        }
        else if (vxSetMetaFormatFromReference(m[i], p[i]) != VX_SUCCESS) {
            if (g_verbose) printf("  ce.sync.make: vxSetMetaFormatFromReference failed for parameter %u\n", i);
            return VX_ERROR_INVALID_PARAMETERS;
        }
    }
    return VX_SUCCESS;
}

vx_status VX_CALLBACK makeKernel(vx_node, const vx_reference *p, vx_uint32)
{
    vx_uint8 seed = 0;
    vx_rectangle_t r1 = { 0, 0, 1, 1 };
    vx_imagepatch_addressing_t a1 = { 1, 1, 1, 1 };
    vxCopyImagePatch((vx_image)p[MK_IN], &r1, 0, &a1, &seed, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
    vx_uint8 lut[256];
    for (int i = 0; i < 256; i++) lut[i] = (vx_uint8)(255 - i + seed);
    vx_status s = vxCopyLUT((vx_lut)p[MK_LUT], lut, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
    vx_float32 mat[3][2] = { { 1, 0 }, { 0, 1 }, { (vx_float32)(seed % 3), (vx_float32)(seed % 2) } };
    s |= vxCopyMatrix((vx_matrix)p[MK_MAT], mat, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
    vx_rectangle_t rr = { 0, 0, W, H };
    std::vector<vx_coordinates2df_t> map(W * H);
    for (vx_uint32 y = 0; y < H; y++) for (vx_uint32 x = 0; x < W; x++)
        map[y * W + x] = { (vx_float32)(x + seed % 3), (vx_float32)y };
    s |= vxCopyRemapPatch((vx_remap)p[MK_REMAP], &rr, W * sizeof(vx_coordinates2df_t), map.data(), VX_TYPE_COORDINATES2DF, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
    vx_size start[2] = { 0, 0 }, end[2] = { 8, 6 }, stride[2] = { sizeof(vx_int16), 8 * sizeof(vx_int16) };
    vx_int16 t[48];
    for (int i = 0; i < 48; i++) t[i] = (vx_int16)(i * 3 - seed);
    s |= vxCopyTensorPatch((vx_tensor)p[MK_TENSOR], 2, start, end, stride, t, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
    return s;
}

// ce.sync.count: input array or distribution -> output UINT32 scalar (number of items / sum of bins)
vx_status VX_CALLBACK countValidate(vx_node, const vx_reference[], vx_uint32, vx_meta_format m[])
{
    vx_enum t = VX_TYPE_UINT32;
    return vxSetMetaFormatAttribute(m[1], VX_SCALAR_TYPE, &t, sizeof(t));
}

vx_status VX_CALLBACK countKernel(vx_node, const vx_reference *p, vx_uint32)
{
    vx_enum type = 0;
    vxQueryReference(p[0], VX_REFERENCE_TYPE, &type, sizeof(type));
    vx_uint32 total = 0;
    if (type == VX_TYPE_ARRAY) {
        vx_size n = 0;
        vxQueryArray((vx_array)p[0], VX_ARRAY_NUMITEMS, &n, sizeof(n));
        total = (vx_uint32)n;
    }
    else if (type == VX_TYPE_DISTRIBUTION) {
        vx_size bins = 0;
        vxQueryDistribution((vx_distribution)p[0], VX_DISTRIBUTION_BINS, &bins, sizeof(bins));
        std::vector<vx_uint32> h(bins);
        vxCopyDistribution((vx_distribution)p[0], h.data(), VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
        for (auto v : h) total += v;
    }
    return vxCopyScalar((vx_scalar)p[1], &total, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
}

vx_kernel addKernel(vx_context ctx, const char *name, vx_kernel_f f, vx_kernel_validate_f v, const std::vector<std::pair<vx_enum, vx_enum>> &params)
{
    vx_enum id = 0;
    vxAllocateUserKernelId(ctx, &id);
    vx_kernel k = vxAddUserKernel(ctx, name, id, f, (vx_uint32)params.size(), v, nullptr, nullptr);
    if (vxGetStatus((vx_reference)k) != VX_SUCCESS) return k;
    for (vx_uint32 i = 0; i < params.size(); i++)
        vxAddParameterToKernel(k, i, params[i].first, params[i].second, VX_PARAMETER_STATE_REQUIRED);
    vxFinalizeKernel(k);
    return k;
}

vx_node userNode(vx_graph g, vx_kernel k, const std::vector<vx_reference> &refs)
{
    vx_node n = vxCreateGenericNode(g, k);
    for (vx_uint32 i = 0; i < refs.size(); i++) vxSetParameterByIndex(n, i, refs[i]);
    return n;
}

// ---------------- graph 1: image ping-pong + changing inputs ----------------
// in(ROI of a bigger image) -> Gaussian -> Not -> TableLookup(lut) -> Convolve(conv) -> WarpAffine(matrix) -> Remap(remap)
//   -> Threshold(thr) -> And(uniform) -> out
// processed 3 times; between runs the ROI patch, LUT, matrix, convolution, remap and threshold are rewritten
struct RunResult { std::vector<uint64_t> hashes; bool ok = true; };

RunResult runImageChain(vx_context ctx, Mode mode)
{
    RunResult res;
    vx_graph g = vxCreateGraph(ctx);
    vx_image big = vxCreateImage(ctx, W + 8, H + 6, VX_DF_IMAGE_U8);
    fillImage(big, 1);
    vx_rectangle_t roiRect = { 4, 2, 4 + W, 2 + H };
    vx_image in = vxCreateImageFromROI(big, &roiRect);
    vx_image v[8];
    // CE_SYNC_STAGES=1: non-virtual intermediates, hashed after every run (to locate a mismatch)
    bool stages = getenv("CE_SYNC_STAGES") && atoi(getenv("CE_SYNC_STAGES")) > 0;
    for (auto &x : v) x = stages ? vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8) : vxCreateVirtualImage(g, W, H, VX_DF_IMAGE_U8);
    vx_image out = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8);
    vx_pixel_value_t pv; pv.U8 = 0xF7;
    vx_image uni = vxCreateUniformImage(ctx, W, H, VX_DF_IMAGE_U8, &pv);
    vx_lut lut = vxCreateLUT(ctx, VX_TYPE_UINT8, 256);
    vx_convolution conv = vxCreateConvolution(ctx, 3, 3);
    vx_matrix mat = vxCreateMatrix(ctx, VX_TYPE_FLOAT32, 2, 3);
    vx_remap rmp = vxCreateRemap(ctx, W, H, W, H);
    vx_threshold thr = vxCreateThresholdForImage(ctx, VX_THRESHOLD_TYPE_BINARY, VX_DF_IMAGE_U8, VX_DF_IMAGE_U8);

    auto writeParams = [&](int run) {
        vx_uint8 l[256];
        for (int i = 0; i < 256; i++) l[i] = (vx_uint8)(i * (run + 1) + 3 * run);
        vxCopyLUT(lut, l, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        vx_int16 c[9] = { 1, 1, 1, 1, (vx_int16)(1 + run), 1, 1, 1, 1 };
        vxCopyConvolutionCoefficients(conv, c, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        vx_uint32 scale = 16;
        vxSetConvolutionAttribute(conv, VX_CONVOLUTION_SCALE, &scale, sizeof(scale));
        vx_float32 m[3][2] = { { 1, 0 }, { 0, 1 }, { (vx_float32)run, (vx_float32)(2 - run) } };
        vxCopyMatrix(mat, m, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        vx_rectangle_t rr = { 0, 0, W, H };
        vx_map_id id; vx_size stride = 0; void *ptr = nullptr;
        if (vxMapRemapPatch(rmp, &rr, &id, &stride, &ptr, VX_TYPE_COORDINATES2DF, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST) == VX_SUCCESS) {
            for (vx_uint32 y = 0; y < H; y++) for (vx_uint32 x = 0; x < W; x++) {
                vx_coordinates2df_t *c2 = (vx_coordinates2df_t *)((vx_uint8 *)ptr + y * stride) + x;
                c2->x = (vx_float32)x + (vx_float32)run; c2->y = (vx_float32)y + (vx_float32)(run & 1);
            }
            vxUnmapRemapPatch(rmp, id);
        }
        vx_pixel_value_t tv; tv.U8 = (vx_uint8)(60 + 40 * run);
        vxCopyThresholdValue(thr, &tv, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        vx_pixel_value_t t1, t0; t1.U8 = 0xFF; t0.U8 = 0;
        vxCopyThresholdOutput(thr, &t1, &t0, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
    };

    vx_node n[9] = {
        vxGaussian3x3Node(g, in, v[0]),
        vxNotNode(g, v[0], v[1]),
        vxTableLookupNode(g, v[1], lut, v[2]),
        vxConvolveNode(g, v[2], conv, v[3]),
        vxWarpAffineNode(g, v[3], mat, VX_INTERPOLATION_NEAREST_NEIGHBOR, v[4]),
        vxRemapNode(g, v[4], rmp, VX_INTERPOLATION_NEAREST_NEIGHBOR, v[5]),
        vxThresholdNode(g, v[5], thr, v[6]),
        vxAndNode(g, v[6], uni, v[7]),
        vxOrNode(g, v[7], in, out),
    };
    for (int i = 0; i < 9; i++) pin(n[i], mode, (i & 1) == 0);
    setConstantBorder(n[4]);
    setConstantBorder(n[5]);
    writeParams(0);
    vx_status s = vxVerifyGraph(g);
    CHECK(s == VX_SUCCESS, "image chain (%s): verify -> %d", kModeName[mode], s);
    res.ok = (s == VX_SUCCESS);
    for (int run = 0; run < 3 && res.ok; run++) {
        if (run) {
            writeParams(run);
            // rewrite part of the ROI through the ROI image and the rest through the parent image
            vx_rectangle_t part = { 0, 0, W / 2, H / 2 };
            fillImage(in, 10 + run, &part);
            vx_rectangle_t bp = { W / 2, H / 2, W + 8, H + 6 };
            fillImage(big, 20 + run, &bp);
        }
        s = vxProcessGraph(g);
        CHECK(s == VX_SUCCESS, "image chain (%s) run %d -> %d", kModeName[mode], run, s);
        res.hashes.push_back(interiorHash(out));
        if (stages) {
            printf("  stages %-5s run %d:", kModeName[mode], run);
            for (auto &x : v) printf(" %04x", (unsigned)(interiorHash(x) & 0xFFFF));
            printf("\n");
        }
    }
    for (int i = 0; i < 9; i++) vxReleaseNode(&n[i]);
    for (auto &x : v) vxReleaseImage(&x);
    vxReleaseImage(&out); vxReleaseImage(&uni); vxReleaseImage(&in); vxReleaseImage(&big);
    vxReleaseLUT(&lut); vxReleaseConvolution(&conv); vxReleaseMatrix(&mat); vxReleaseRemap(&rmp); vxReleaseThreshold(&thr);
    vxReleaseGraph(&g);
    return res;
}

// ---------------- graph 2: objects produced by a CPU user kernel, consumed by GPU nodes ----------------
// seed image -> ce.sync.make (CPU) -> lut, matrix, remap, tensor  (conv is written on the host)
//   img -> TableLookup(lut) -> Convolve(conv) -> WarpAffine(matrix) -> Remap(remap) -> out
//   tensor -> Copy -> Copy(CPU in mixed) -> tout
RunResult runProducedObjects(vx_context ctx, vx_kernel kMake, Mode mode)
{
    RunResult res;
    vx_graph g = vxCreateGraph(ctx);
    vx_image seed = vxCreateImage(ctx, 4, 4, VX_DF_IMAGE_U8);
    vx_image img = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8);
    fillImage(img, 3);
    vx_image out = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8);
    vx_image v[3];
    for (auto &x : v) x = vxCreateVirtualImage(g, W, H, VX_DF_IMAGE_U8);
    vx_lut lut = vxCreateLUT(ctx, VX_TYPE_UINT8, 256);
    vx_convolution conv = vxCreateConvolution(ctx, 3, 3);
    {
        vx_int16 c[9] = { 1, 2, 1, 2, 4, 2, 1, 2, 1 };
        vxCopyConvolutionCoefficients(conv, c, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        vx_uint32 scale = 16;
        vxSetConvolutionAttribute(conv, VX_CONVOLUTION_SCALE, &scale, sizeof(scale));
    }
    vx_matrix mat = vxCreateMatrix(ctx, VX_TYPE_FLOAT32, 2, 3);
    vx_remap rmp = vxCreateRemap(ctx, W, H, W, H);
    vx_size dims[2] = { 8, 6 };
    vx_tensor tp = vxCreateTensor(ctx, 2, dims, VX_TYPE_INT16, 0);
    vx_tensor tc = vxCreateTensor(ctx, 2, dims, VX_TYPE_INT16, 0);
    vx_tensor ts = vxCreateVirtualTensor(g, 2, dims, VX_TYPE_INT16, 0);
    vx_tensor tout = vxCreateTensor(ctx, 2, dims, VX_TYPE_INT16, 0);
    {
        vx_size start[2] = { 0, 0 }, stride[2] = { sizeof(vx_int16), 8 * sizeof(vx_int16) };
        vx_int16 c[48];
        for (int i = 0; i < 48; i++) c[i] = (vx_int16)(100 - i);
        vxCopyTensorPatch(tc, 2, start, dims, stride, c, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
    }
    vx_float32 one = 1.0f;
    vx_scalar sc = vxCreateScalar(ctx, VX_TYPE_FLOAT32, &one);
    vx_node nm = userNode(g, kMake, { (vx_reference)seed, (vx_reference)lut, (vx_reference)mat, (vx_reference)rmp, (vx_reference)tp });
    vx_node n[6] = {
        vxTableLookupNode(g, img, lut, v[0]),
        vxConvolveNode(g, v[0], conv, v[1]),
        vxWarpAffineNode(g, v[1], mat, VX_INTERPOLATION_NEAREST_NEIGHBOR, v[2]),
        vxRemapNode(g, v[2], rmp, VX_INTERPOLATION_NEAREST_NEIGHBOR, out),
        vxCopyNode(g, (vx_reference)tp, (vx_reference)ts),
        vxCopyNode(g, (vx_reference)ts, (vx_reference)tout),
    };
    pin(nm, M_CPU, false);
    for (int i = 0; i < 6; i++) pin(n[i], mode, i != 5);
    setConstantBorder(n[2]);
    setConstantBorder(n[3]);
    vx_status s = vxVerifyGraph(g);
    CHECK(s == VX_SUCCESS, "produced objects (%s): verify -> %d", kModeName[mode], s);
    res.ok = (s == VX_SUCCESS);
    for (int run = 0; run < 3 && res.ok; run++) {
        vx_pixel_value_t pv; pv.U8 = (vx_uint8)(run * 5);
        vxSetImagePixelValues(seed, &pv);
        s = vxProcessGraph(g);
        CHECK(s == VX_SUCCESS, "produced objects (%s) run %d -> %d", kModeName[mode], run, s);
        res.hashes.push_back(interiorHash(out));
        vx_size start[2] = { 0, 0 }, stride[2] = { sizeof(vx_int16), 8 * sizeof(vx_int16) };
        vx_int16 t[48] = { 0 };
        vxCopyTensorPatch(tout, 2, start, dims, stride, t, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
        res.hashes.push_back(fnv(t, sizeof(t)));
        // read the objects the CPU node wrote back on the host
        vx_uint8 l[256];
        vxCopyLUT(lut, l, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
        res.hashes.push_back(fnv(l, sizeof(l)));
    }
    vxReleaseNode(&nm);
    for (int i = 0; i < 6; i++) vxReleaseNode(&n[i]);
    for (auto &x : v) vxReleaseImage(&x);
    vxReleaseImage(&seed); vxReleaseImage(&img); vxReleaseImage(&out);
    vxReleaseLUT(&lut); vxReleaseConvolution(&conv); vxReleaseMatrix(&mat); vxReleaseRemap(&rmp);
    vxReleaseTensor(&tp); vxReleaseTensor(&tc); vxReleaseTensor(&ts); vxReleaseTensor(&tout);
    vxReleaseScalar(&sc);
    vxReleaseGraph(&g);
    return res;
}

// ---------------- graph 3: arrays and distributions produced on the GPU, consumed on the CPU ----------------
// img -> FastCorners -> corners -> ce.sync.count -> n1
// img -> Histogram -> dist -> ce.sync.count -> n2
// img -> Harris -> hc (virtual) -> ce.sync.count -> n3
// img -> MeanStdDev, MinMaxLoc (scalar outputs read after the run)
RunResult runArrays(vx_context ctx, vx_kernel kCount, Mode mode)
{
    RunResult res;
    vx_graph g = vxCreateGraph(ctx);
    vx_image img = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8);
    vx_array corners = vxCreateArray(ctx, VX_TYPE_KEYPOINT, 1000);
    vx_array hc = vxCreateVirtualArray(g, VX_TYPE_KEYPOINT, 1000);
    vx_distribution dist = vxCreateDistribution(ctx, 16, 0, 256);
    vx_float32 ft = 30.0f, hs = 0.0001f, hd = 3.0f, hk = 0.04f, mean = 0, sd = 0;
    vx_scalar sft = vxCreateScalar(ctx, VX_TYPE_FLOAT32, &ft), shs = vxCreateScalar(ctx, VX_TYPE_FLOAT32, &hs);
    vx_scalar shd = vxCreateScalar(ctx, VX_TYPE_FLOAT32, &hd), shk = vxCreateScalar(ctx, VX_TYPE_FLOAT32, &hk);
    vx_scalar smean = vxCreateScalar(ctx, VX_TYPE_FLOAT32, &mean), ssd = vxCreateScalar(ctx, VX_TYPE_FLOAT32, &sd);
    vx_uint8 mn = 0, mx = 0;
    vx_scalar smin = vxCreateScalar(ctx, VX_TYPE_UINT8, &mn), smax = vxCreateScalar(ctx, VX_TYPE_UINT8, &mx);
    vx_uint32 zero = 0;
    vx_scalar c1 = vxCreateScalar(ctx, VX_TYPE_UINT32, &zero), c2 = vxCreateScalar(ctx, VX_TYPE_UINT32, &zero), c3 = vxCreateScalar(ctx, VX_TYPE_UINT32, &zero);
    vx_node n[8] = {
        vxFastCornersNode(g, img, sft, vx_true_e, corners, nullptr),
        userNode(g, kCount, { (vx_reference)corners, (vx_reference)c1 }),
        vxHistogramNode(g, img, dist),
        userNode(g, kCount, { (vx_reference)dist, (vx_reference)c2 }),
        vxHarrisCornersNode(g, img, shs, shd, shk, 3, 3, hc, nullptr),
        userNode(g, kCount, { (vx_reference)hc, (vx_reference)c3 }),
        vxMeanStdDevNode(g, img, smean, ssd),
        vxMinMaxLocNode(g, img, smin, smax, nullptr, nullptr, nullptr, nullptr),
    };
    for (int i = 0; i < 8; i++) {
        bool userKernel = (i == 1 || i == 3 || i == 5);
        if (userKernel) pin(n[i], M_CPU, false);
        else pin(n[i], mode, true);
    }
    vx_status s = vxVerifyGraph(g);
    CHECK(s == VX_SUCCESS, "arrays (%s): verify -> %d", kModeName[mode], s);
    res.ok = (s == VX_SUCCESS);
    for (int run = 0; run < 3 && res.ok; run++) {
        fillImage(img, 40 + run * 3);
        s = vxProcessGraph(g);
        CHECK(s == VX_SUCCESS, "arrays (%s) run %d -> %d", kModeName[mode], run, s);
        vx_uint32 n1 = 0, n2 = 0, n3 = 0;
        vxCopyScalar(c1, &n1, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
        vxCopyScalar(c2, &n2, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
        vxCopyScalar(c3, &n3, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
        vx_size items = 0;
        vxQueryArray(corners, VX_ARRAY_NUMITEMS, &items, sizeof(items));
        CHECK(items == n1, "arrays (%s): CPU node saw %u corners, array has %zu", kModeName[mode], n1, (size_t)items);
        CHECK(n2 == W * H, "arrays (%s): histogram total %u", kModeName[mode], n2);
        vxCopyScalar(smin, &mn, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
        vxCopyScalar(smax, &mx, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
        // corner order may differ between devices, so only counts, min and max are compared
        uint64_t h = fnv(&n1, sizeof(n1));
        h = fnv(&n2, sizeof(n2), h);
        h = fnv(&mn, 1, h); h = fnv(&mx, 1, h);
        res.hashes.push_back(h);
        // host-side edits between runs: the next run must overwrite them
        vx_keypoint_t kp = {};
        vxAddArrayItems(corners, 1, &kp, sizeof(kp));
        vxTruncateArray(corners, 0);
    }
    for (auto &x : n) vxReleaseNode(&x);
    vxReleaseImage(&img); vxReleaseArray(&corners); vxReleaseArray(&hc); vxReleaseDistribution(&dist);
    for (vx_scalar *x : { &sft, &shs, &shd, &shk, &smean, &ssd, &smin, &smax, &c1, &c2, &c3 }) vxReleaseScalar(x);
    vxReleaseGraph(&g);
    return res;
}

// ---------------- graph 4: Canny (canny stack on the GPU), optical flow, pyramids in mixed graphs ----------------
RunResult runFeatures(vx_context ctx, Mode mode)
{
    RunResult res;
    vx_graph g = vxCreateGraph(ctx);
    vx_image img = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8);
    vx_image img2 = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8);
    vx_image edges = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8);
    vx_image e2 = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8);
    vx_threshold hyst = vxCreateThresholdForImage(ctx, VX_THRESHOLD_TYPE_RANGE, VX_DF_IMAGE_U8, VX_DF_IMAGE_U8);
    vx_pixel_value_t lo, hi; lo.U8 = 40; hi.U8 = 120;
    vxCopyThresholdRange(hyst, &lo, &hi, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
    vx_pyramid p1 = vxCreatePyramid(ctx, 3, VX_SCALE_PYRAMID_HALF, W, H, VX_DF_IMAGE_U8);
    vx_pyramid p2 = vxCreatePyramid(ctx, 3, VX_SCALE_PYRAMID_HALF, W, H, VX_DF_IMAGE_U8);
    vx_array pts = vxCreateArray(ctx, VX_TYPE_KEYPOINT, 64), est = vxCreateArray(ctx, VX_TYPE_KEYPOINT, 64);
    vx_array outPts = vxCreateArray(ctx, VX_TYPE_KEYPOINT, 64);
    std::vector<vx_keypoint_t> kp;
    for (int i = 0; i < 16; i++) { vx_keypoint_t k = {}; k.x = 8 + (i % 4) * 12; k.y = 8 + (i / 4) * 9; k.tracking_status = 1; kp.push_back(k); }
    vxAddArrayItems(pts, kp.size(), kp.data(), sizeof(vx_keypoint_t));
    vxAddArrayItems(est, kp.size(), kp.data(), sizeof(vx_keypoint_t));
    vx_float32 eps = 0.01f; vx_uint32 iters = 5; vx_bool use = vx_true_e;
    vx_scalar seps = vxCreateScalar(ctx, VX_TYPE_FLOAT32, &eps), sit = vxCreateScalar(ctx, VX_TYPE_UINT32, &iters), suse = vxCreateScalar(ctx, VX_TYPE_BOOL, &use);
    vx_node n[5] = {
        vxCannyEdgeDetectorNode(g, img, hyst, 3, VX_NORM_L1, edges),
        vxNotNode(g, edges, e2),
        vxGaussianPyramidNode(g, img, p1),
        vxGaussianPyramidNode(g, img2, p2),
        vxOpticalFlowPyrLKNode(g, p1, p2, pts, est, outPts, VX_TERM_CRITERIA_BOTH, seps, sit, suse, 5),
    };
    for (int i = 0; i < 5; i++) pin(n[i], mode, (i & 1) == 0);
    vx_status s = vxVerifyGraph(g);
    CHECK(s == VX_SUCCESS, "features (%s): verify -> %d", kModeName[mode], s);
    res.ok = (s == VX_SUCCESS);
    for (int run = 0; run < 2 && res.ok; run++) {
        fillImage(img, 70 + run);
        fillImage(img2, 71 + run);
        s = vxProcessGraph(g);
        CHECK(s == VX_SUCCESS, "features (%s) run %d -> %d", kModeName[mode], run, s);
        res.hashes.push_back(imageHash(e2));
        res.hashes.push_back(imageHash(edges));
    }
    for (auto &x : n) vxReleaseNode(&x);
    vxReleaseImage(&img); vxReleaseImage(&img2); vxReleaseImage(&edges); vxReleaseImage(&e2);
    vxReleaseThreshold(&hyst); vxReleasePyramid(&p1); vxReleasePyramid(&p2);
    vxReleaseArray(&pts); vxReleaseArray(&est); vxReleaseArray(&outPts);
    vxReleaseScalar(&seps); vxReleaseScalar(&sit); vxReleaseScalar(&suse);
    vxReleaseGraph(&g);
    return res;
}

// ---------------- directives and profiling on GPU-resident objects ----------------
void dumpProfileToStdout(void *g)
{
    vxQueryGraph((vx_graph)g, VX_GRAPH_ATTRIBUTE_AMD_PERFORMANCE_INTERNAL_PROFILE, (void *)"stdout", 0);
}

void runDirectives(vx_context ctx)
{
    vx_graph g = vxCreateGraph(ctx);
    vx_image nv12 = vxCreateImage(ctx, W, H, VX_DF_IMAGE_NV12);
    vx_image big = vxCreateImage(ctx, W + 8, H + 8, VX_DF_IMAGE_U8);
    vx_rectangle_t rr = { 8, 8, W + 8, H + 8 };
    vx_image roi = vxCreateImageFromROI(big, &rr);
    vx_image rgb = vxCreateVirtualImage(g, W, H, VX_DF_IMAGE_RGB);
    vx_image v[5];
    for (auto &x : v) x = vxCreateVirtualImage(g, W, H, VX_DF_IMAGE_U8);
    vx_image out = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8);
    vx_lut lut = vxCreateLUT(ctx, VX_TYPE_UINT8, 256);
    vx_lut lutUnused = vxCreateLUT(ctx, VX_TYPE_UINT8, 256);
    vx_convolution conv = vxCreateConvolution(ctx, 3, 3);
    vx_int16 c[9] = { 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    vxCopyConvolutionCoefficients(conv, c, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
    vx_matrix mat = vxCreateMatrix(ctx, VX_TYPE_FLOAT32, 2, 3);
    vx_float32 m[3][2] = { { 1, 0 }, { 0, 1 }, { 0, 0 } };
    vxCopyMatrix(mat, m, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
    vx_matrix matUnused = vxCreateMatrix(ctx, VX_TYPE_FLOAT32, 2, 3);
    vx_remap rmp = vxCreateRemap(ctx, W, H, W, H);
    {
        std::vector<vx_coordinates2df_t> map(W * H);
        for (vx_uint32 y = 0; y < H; y++) for (vx_uint32 x = 0; x < W; x++) map[y * W + x] = { (vx_float32)x, (vx_float32)y };
        vx_rectangle_t full = { 0, 0, W, H };
        vxCopyRemapPatch(rmp, &full, W * sizeof(vx_coordinates2df_t), map.data(), VX_TYPE_COORDINATES2DF, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
    }
    vx_array corners = vxCreateArray(ctx, VX_TYPE_KEYPOINT, 500);
    vx_float32 ft = 20.0f;
    vx_scalar sft = vxCreateScalar(ctx, VX_TYPE_FLOAT32, &ft);
    vx_size dims[2] = { 8, 4 };
    vx_tensor t0 = vxCreateTensor(ctx, 2, dims, VX_TYPE_INT16, 0), t1 = vxCreateTensor(ctx, 2, dims, VX_TYPE_INT16, 0);
    fillImage(nv12, 5);
    fillImage(big, 6);
    vx_node n[9] = {
        vxColorConvertNode(g, nv12, rgb),
        vxChannelExtractNode(g, rgb, VX_CHANNEL_R, v[0]),
        vxTableLookupNode(g, v[0], lut, v[1]),
        vxConvolveNode(g, v[1], conv, v[2]),
        vxWarpAffineNode(g, v[2], mat, VX_INTERPOLATION_NEAREST_NEIGHBOR, v[3]),
        vxRemapNode(g, v[3], rmp, VX_INTERPOLATION_NEAREST_NEIGHBOR, v[4]),
        vxAddNode(g, v[4], roi, VX_CONVERT_POLICY_SATURATE, out),
        vxFastCornersNode(g, out, sft, vx_true_e, corners, nullptr),
        vxCopyNode(g, (vx_reference)t0, (vx_reference)t1),
    };
    for (auto &x : n) pin(x, M_GPU, true);
    setConstantBorder(n[4]);
    setConstantBorder(n[5]);
    CHECK_OK(vxDirective((vx_reference)g, VX_DIRECTIVE_AMD_ENABLE_PROFILE_CAPTURE));
    CHECK_OK(vxDirective((vx_reference)g, VX_DIRECTIVE_ENABLE_PERFORMANCE));
    vx_status s = vxVerifyGraph(g);
    CHECK(s == VX_SUCCESS, "directives graph: verify -> %d", s);
    for (int run = 0; run < 2 && s == VX_SUCCESS; run++) {
        CHECK_OK(vxProcessGraph(g));
        // host copies of the GPU objects, pushed back to the device with a directive
        vx_keypoint_t kp = {};
        vxAddArrayItems(corners, 1, &kp, sizeof(kp));
        vx_reference objs[] = { (vx_reference)nv12, (vx_reference)roi, (vx_reference)big, (vx_reference)lut, (vx_reference)conv,
                                (vx_reference)mat, (vx_reference)rmp, (vx_reference)corners, (vx_reference)t0, (vx_reference)out };
        for (vx_reference r : objs) {
            vx_status d = vxDirective(r, VX_DIRECTIVE_AMD_COPY_TO_HIPMEM);
            if (g_verbose) printf("  COPY_TO_HIPMEM on %p -> %d\n", (void *)r, d);
        }
        vxTruncateArray(corners, 0);
        vxDirective((vx_reference)corners, VX_DIRECTIVE_AMD_COPY_TO_HIPMEM);   // empty array: nothing to copy
    }
    // objects that never reached the GPU
    CHECK_FAIL(vxDirective((vx_reference)lutUnused, VX_DIRECTIVE_AMD_COPY_TO_HIPMEM));
    CHECK_FAIL(vxDirective((vx_reference)matUnused, VX_DIRECTIVE_AMD_COPY_TO_HIPMEM));
    // read-only: convolution and matrix (with a host buffer) only
    CHECK_OK(vxDirective((vx_reference)conv, VX_DIRECTIVE_AMD_READ_ONLY));
    CHECK_OK(vxDirective((vx_reference)mat, VX_DIRECTIVE_AMD_READ_ONLY));
    CHECK_FAIL(vxDirective((vx_reference)lut, VX_DIRECTIVE_AMD_READ_ONLY));
    vxDirective((vx_reference)matUnused, VX_DIRECTIVE_AMD_READ_ONLY);
    // logging/performance on non-graph objects, profile capture on a non-graph, unknown directive
    CHECK_OK(vxDirective((vx_reference)lut, VX_DIRECTIVE_ENABLE_LOGGING));
    CHECK_OK(vxDirective((vx_reference)lut, VX_DIRECTIVE_DISABLE_LOGGING));
    CHECK_OK(vxDirective((vx_reference)n[0], VX_DIRECTIVE_ENABLE_PERFORMANCE));
    CHECK_OK(vxDirective((vx_reference)n[0], VX_DIRECTIVE_DISABLE_PERFORMANCE));
    CHECK_FAIL(vxDirective((vx_reference)lut, VX_DIRECTIVE_AMD_ENABLE_PROFILE_CAPTURE));
    CHECK_FAIL(vxDirective((vx_reference)lut, VX_DIRECTIVE_AMD_DISABLE_GPU_FLUSH));
    CHECK_FAIL(vxDirective((vx_reference)lut, 0x7FFFFFF));
    CHECK_FAIL(vxDirective(nullptr, VX_DIRECTIVE_ENABLE_LOGGING));
    // performance profile: stdout, a file, an unwritable path; internal averages
    std::string text = ceCaptureStdout(dumpProfileToStdout, g);
    CHECK(text.find("GRAPH") != std::string::npos, "profile on stdout has the graph line");
    CHECK(text.find("PROFILER-OUTPUT") != std::string::npos, "profile on stdout has the profiler output");
    std::string path = ceTempPath("profile.csv");
    CHECK_OK(vxQueryGraph(g, VX_GRAPH_ATTRIBUTE_AMD_PERFORMANCE_INTERNAL_PROFILE, (void *)path.c_str(), 0));
    FILE *fp = fopen(path.c_str(), "r");
    CHECK(fp != nullptr, "profile file %s written", path.c_str());
    if (fp) fclose(fp);
    remove(path.c_str());
    CHECK_FAIL(vxQueryGraph(g, VX_GRAPH_ATTRIBUTE_AMD_PERFORMANCE_INTERNAL_PROFILE, (void *)"/nonexistent-dir/x/profile.csv", 0));
    AgoGraphPerfInternalInfo perf = {};
    CHECK_OK(vxQueryGraph(g, VX_GRAPH_ATTRIBUTE_AMD_PERFORMANCE_INTERNAL_AVG, &perf, sizeof(perf)));
    CHECK_OK(vxQueryGraph(g, VX_GRAPH_ATTRIBUTE_AMD_PERFORMANCE_INTERNAL_LAST, &perf, sizeof(perf)));
    CHECK_OK(vxDirective((vx_reference)g, VX_DIRECTIVE_AMD_DISABLE_PROFILE_CAPTURE));
    if (s == VX_SUCCESS) CHECK_OK(vxProcessGraph(g));
    for (auto &x : n) vxReleaseNode(&x);
    for (auto &x : v) vxReleaseImage(&x);
    vxReleaseImage(&nv12); vxReleaseImage(&roi); vxReleaseImage(&big); vxReleaseImage(&rgb); vxReleaseImage(&out);
    vxReleaseLUT(&lut); vxReleaseLUT(&lutUnused); vxReleaseConvolution(&conv); vxReleaseMatrix(&mat); vxReleaseMatrix(&matUnused);
    vxReleaseRemap(&rmp); vxReleaseArray(&corners); vxReleaseScalar(&sft); vxReleaseTensor(&t0); vxReleaseTensor(&t1);
    vxReleaseGraph(&g);
}

void compare(const char *what, const RunResult &ref, const RunResult &r, Mode mode)
{
    if (!ref.ok || !r.ok) return;
    CHECK(ref.hashes.size() == r.hashes.size(), "%s (%s): %zu results vs %zu on cpu", what, kModeName[mode], r.hashes.size(), ref.hashes.size());
    for (size_t i = 0; i < ref.hashes.size() && i < r.hashes.size(); i++)
        CHECK(ref.hashes[i] == r.hashes[i], "%s (%s): result %zu differs from the cpu result", what, kModeName[mode], i);
}

} // namespace

void section_gpu_sync()
{
    vx_context ctx = ceCreateContext();
    CHECK_REF(ctx);
    // is there a GPU? (a 1-node graph pinned to the GPU verifies only when there is one)
    {
        vx_graph g = vxCreateGraph(ctx);
        vx_image a = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8), b = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8);
        vx_node n = vxNotNode(g, a, b);
        g_gpuAvailable = (vxSetNodeTarget(n, VX_TARGET_STRING, "gpu") == VX_SUCCESS) && (vxVerifyGraph(g) == VX_SUCCESS);
        vxReleaseNode(&n); vxReleaseImage(&a); vxReleaseImage(&b); vxReleaseGraph(&g);
    }
    printf("  GPU target %s\n", g_gpuAvailable ? "available" : "not available (all graphs run on the CPU)");
    vx_kernel kMake = addKernel(ctx, "ce.sync.make", makeKernel, makeValidate,
        { { VX_INPUT, VX_TYPE_IMAGE }, { VX_OUTPUT, VX_TYPE_LUT }, { VX_OUTPUT, VX_TYPE_MATRIX },
          { VX_OUTPUT, VX_TYPE_REMAP }, { VX_OUTPUT, VX_TYPE_TENSOR } });
    vx_kernel kCount = addKernel(ctx, "ce.sync.count", countKernel, countValidate,
        { { VX_INPUT, VX_TYPE_REFERENCE }, { VX_OUTPUT, VX_TYPE_SCALAR } });
    CHECK_REF(kMake);
    CHECK_REF(kCount);

    RunResult ref[4];
    for (int m = M_CPU; m <= M_GPU; m++) {
        Mode mode = (Mode)m;
        if (mode != M_CPU && !g_gpuAvailable) break;
        RunResult r[4] = { runImageChain(ctx, mode), runProducedObjects(ctx, kMake, mode), runArrays(ctx, kCount, mode), runFeatures(ctx, mode) };
        if (mode == M_CPU) { for (int i = 0; i < 4; i++) ref[i] = r[i]; continue; }
        compare("image chain", ref[0], r[0], mode);
        compare("produced objects", ref[1], r[1], mode);
        compare("arrays", ref[2], r[2], mode);
        // Canny and optical flow are not bit-exact between devices: only run them
    }
    if (g_gpuAvailable) runDirectives(ctx);
    vxReleaseKernel(&kMake);
    vxReleaseKernel(&kCount);
    vxReleaseContext(&ctx);
}
