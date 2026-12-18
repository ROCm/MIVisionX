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

// section verify_errors: output meta checks in agoVerifyNode.
// For every object type a user kernel with one output is verified with an output meta that is
//   - correct (graph must verify and process),
//   - deliberately mismatched (format, size, levels, item type, capacity, scalar type, matrix shape,
//     threshold type, tensor dims/type: graph must fail to verify),
//   - filling in an unspecified virtual object (virtual image/pyramid/array/object array created without
//     format/size/item type: graph must verify and the object must take the meta values).
// Also: legacy vxAddKernel input/output validators, a missing required argument, an output of an unsupported
// type on a VX_TYPE_REFERENCE parameter, and the valid-rectangle callback.
#include "coverage_extended.h"
#include <VX/vx_compatibility.h>

namespace {

const vx_uint32 W = 32, H = 16;

// the meta writer for the case that is being verified
void (*g_setMeta)(vx_meta_format, vx_reference) = nullptr;

vx_status VX_CALLBACK nopKernel(vx_node, const vx_reference *, vx_uint32) { return VX_SUCCESS; }

vx_status VX_CALLBACK caseValidate(vx_node, const vx_reference p[], vx_uint32, vx_meta_format m[])
{
    if (g_setMeta) g_setMeta(m[0], p[0]);
    return VX_SUCCESS;
}

template <typename T> void setAttr(vx_meta_format m, vx_enum a, T v) { vxSetMetaFormatAttribute(m, a, &v, sizeof(v)); }

// ---- per-type meta writers ----
void imgOk(vx_meta_format m, vx_reference)        { setAttr<vx_df_image>(m, VX_IMAGE_FORMAT, VX_DF_IMAGE_U8); setAttr<vx_uint32>(m, VX_IMAGE_WIDTH, W); setAttr<vx_uint32>(m, VX_IMAGE_HEIGHT, H); }
void imgBadFormat(vx_meta_format m, vx_reference r) { imgOk(m, r); setAttr<vx_df_image>(m, VX_IMAGE_FORMAT, VX_DF_IMAGE_S16); }
void imgBadWidth(vx_meta_format m, vx_reference r)  { imgOk(m, r); setAttr<vx_uint32>(m, VX_IMAGE_WIDTH, W - 1); }
void imgBadHeight(vx_meta_format m, vx_reference r) { imgOk(m, r); setAttr<vx_uint32>(m, VX_IMAGE_HEIGHT, H + 1); }
void imgUserBuffer(vx_meta_format m, vx_reference r) { imgOk(m, r); setAttr<vx_bool>(m, VX_IMAGE_ATTRIBUTE_AMD_ENABLE_USER_BUFFER_GPU, vx_true_e); }
vx_status VX_CALLBACK validRect(vx_node, vx_uint32, const vx_rectangle_t *const[], vx_rectangle_t *const out[])
{
    out[0]->start_x = 2; out[0]->start_y = 1; out[0]->end_x = W - 2; out[0]->end_y = H - 1;
    return VX_SUCCESS;
}
void imgValidRect(vx_meta_format m, vx_reference r)
{
    imgOk(m, r);
    vx_kernel_image_valid_rectangle_f f = validRect;
    vxSetMetaFormatAttribute(m, VX_VALID_RECT_CALLBACK, &f, sizeof(f));
}

void pyrOk(vx_meta_format m, vx_reference)
{
    setAttr<vx_size>(m, VX_PYRAMID_LEVELS, 3); setAttr<vx_float32>(m, VX_PYRAMID_SCALE, VX_SCALE_PYRAMID_HALF);
    setAttr<vx_df_image>(m, VX_PYRAMID_FORMAT, VX_DF_IMAGE_U8); setAttr<vx_uint32>(m, VX_PYRAMID_WIDTH, W); setAttr<vx_uint32>(m, VX_PYRAMID_HEIGHT, H);
}
void pyrOrb(vx_meta_format m, vx_reference r) { pyrOk(m, r); setAttr<vx_float32>(m, VX_PYRAMID_SCALE, VX_SCALE_PYRAMID_ORB); }
void pyrOdd(vx_meta_format m, vx_reference r) { pyrOk(m, r); setAttr<vx_float32>(m, VX_PYRAMID_SCALE, 0.75f); }
void pyrBadLevels(vx_meta_format m, vx_reference r) { pyrOk(m, r); setAttr<vx_size>(m, VX_PYRAMID_LEVELS, 2); }
void pyrBadScale(vx_meta_format m, vx_reference r)  { pyrOk(m, r); setAttr<vx_float32>(m, VX_PYRAMID_SCALE, VX_SCALE_PYRAMID_ORB); }
void pyrBadFormat(vx_meta_format m, vx_reference r) { pyrOk(m, r); setAttr<vx_df_image>(m, VX_PYRAMID_FORMAT, VX_DF_IMAGE_S16); }
void pyrBadWidth(vx_meta_format m, vx_reference r)  { pyrOk(m, r); setAttr<vx_uint32>(m, VX_PYRAMID_WIDTH, W * 2); }

void arrOk(vx_meta_format m, vx_reference)          { setAttr<vx_enum>(m, VX_ARRAY_ITEMTYPE, VX_TYPE_KEYPOINT); setAttr<vx_size>(m, VX_ARRAY_CAPACITY, 10); }
void arrNoCapacity(vx_meta_format m, vx_reference)  { setAttr<vx_enum>(m, VX_ARRAY_ITEMTYPE, VX_TYPE_KEYPOINT); setAttr<vx_size>(m, VX_ARRAY_CAPACITY, 0); }
void arrBadType(vx_meta_format m, vx_reference r)   { arrOk(m, r); setAttr<vx_enum>(m, VX_ARRAY_ITEMTYPE, VX_TYPE_RECTANGLE); }
void arrTooBig(vx_meta_format m, vx_reference r)    { arrOk(m, r); setAttr<vx_size>(m, VX_ARRAY_CAPACITY, 1000); }

void oaOk(vx_meta_format m, vx_reference)        { setAttr<vx_enum>(m, VX_OBJECT_ARRAY_ITEMTYPE, VX_TYPE_IMAGE); setAttr<vx_size>(m, VX_OBJECT_ARRAY_NUMITEMS, 3); }
void oaBadType(vx_meta_format m, vx_reference r) { oaOk(m, r); setAttr<vx_enum>(m, VX_OBJECT_ARRAY_ITEMTYPE, VX_TYPE_ARRAY); }
void oaTooMany(vx_meta_format m, vx_reference r) { oaOk(m, r); setAttr<vx_size>(m, VX_OBJECT_ARRAY_NUMITEMS, 7); }

void scOk(vx_meta_format m, vx_reference)  { setAttr<vx_enum>(m, VX_SCALAR_TYPE, VX_TYPE_UINT32); }
void scBad(vx_meta_format m, vx_reference) { setAttr<vx_enum>(m, VX_SCALAR_TYPE, VX_TYPE_FLOAT32); }

void matOk(vx_meta_format m, vx_reference)        { setAttr<vx_enum>(m, VX_MATRIX_TYPE, VX_TYPE_FLOAT32); setAttr<vx_size>(m, VX_MATRIX_COLUMNS, 2); setAttr<vx_size>(m, VX_MATRIX_ROWS, 3); }
void matBadType(vx_meta_format m, vx_reference r) { matOk(m, r); setAttr<vx_enum>(m, VX_MATRIX_TYPE, VX_TYPE_INT32); }
void matBadCols(vx_meta_format m, vx_reference r) { matOk(m, r); setAttr<vx_size>(m, VX_MATRIX_COLUMNS, 3); }
void matBadRows(vx_meta_format m, vx_reference r) { matOk(m, r); setAttr<vx_size>(m, VX_MATRIX_ROWS, 2); }

void thrOk(vx_meta_format m, vx_reference)  { setAttr<vx_enum>(m, VX_THRESHOLD_TYPE, VX_THRESHOLD_TYPE_BINARY); }
void thrBad(vx_meta_format m, vx_reference) { setAttr<vx_enum>(m, VX_THRESHOLD_TYPE, VX_THRESHOLD_TYPE_RANGE); }

void tenOk(vx_meta_format m, vx_reference)
{
    vx_size dims[2] = { 4, 3 };
    setAttr<vx_size>(m, VX_TENSOR_NUMBER_OF_DIMS, 2);
    vxSetMetaFormatAttribute(m, VX_TENSOR_DIMS, dims, sizeof(dims));
    setAttr<vx_enum>(m, VX_TENSOR_DATA_TYPE, VX_TYPE_INT16);
    setAttr<vx_int8>(m, VX_TENSOR_FIXED_POINT_POSITION, 0);
}
void tenBadDims(vx_meta_format m, vx_reference r) { tenOk(m, r); vx_size d[2] = { 4, 4 }; vxSetMetaFormatAttribute(m, VX_TENSOR_DIMS, d, sizeof(d)); }
void tenBadNum(vx_meta_format m, vx_reference r)  { tenOk(m, r); setAttr<vx_size>(m, VX_TENSOR_NUMBER_OF_DIMS, 3); }
void tenBadType(vx_meta_format m, vx_reference r) { tenOk(m, r); setAttr<vx_enum>(m, VX_TENSOR_DATA_TYPE, VX_TYPE_UINT8); }
void tenBadFp(vx_meta_format m, vx_reference r)   { tenOk(m, r); setAttr<vx_int8>(m, VX_TENSOR_FIXED_POINT_POSITION, 8); }

void distOk(vx_meta_format m, vx_reference)
{
    setAttr<vx_size>(m, VX_DISTRIBUTION_BINS, 16); setAttr<vx_int32>(m, VX_DISTRIBUTION_OFFSET, 0);
    setAttr<vx_uint32>(m, VX_DISTRIBUTION_RANGE, 256); setAttr<vx_uint32>(m, VX_DISTRIBUTION_WINDOW, 16);
}
void lutOk(vx_meta_format m, vx_reference)   { setAttr<vx_enum>(m, VX_LUT_TYPE, VX_TYPE_UINT8); setAttr<vx_size>(m, VX_LUT_COUNT, 256); }
void remapOk(vx_meta_format m, vx_reference)
{
    setAttr<vx_uint32>(m, VX_REMAP_SOURCE_WIDTH, W); setAttr<vx_uint32>(m, VX_REMAP_SOURCE_HEIGHT, H);
    setAttr<vx_uint32>(m, VX_REMAP_DESTINATION_WIDTH, W); setAttr<vx_uint32>(m, VX_REMAP_DESTINATION_HEIGHT, H);
}
void nothing(vx_meta_format, vx_reference) {}

// ---- objects ----
vx_reference mkImage(vx_context c, vx_graph)       { return (vx_reference)vxCreateImage(c, W, H, VX_DF_IMAGE_U8); }
vx_reference mkVirtImage(vx_context, vx_graph g)   { return (vx_reference)vxCreateVirtualImage(g, 0, 0, VX_DF_IMAGE_VIRT); }
vx_reference mkVirtImageSized(vx_context, vx_graph g) { return (vx_reference)vxCreateVirtualImage(g, W, H, VX_DF_IMAGE_VIRT); }
vx_reference mkPyr(vx_context c, vx_graph)         { return (vx_reference)vxCreatePyramid(c, 3, VX_SCALE_PYRAMID_HALF, W, H, VX_DF_IMAGE_U8); }
vx_reference mkVirtPyr(vx_context, vx_graph g)     { return (vx_reference)vxCreateVirtualPyramid(g, 3, VX_SCALE_PYRAMID_HALF, 0, 0, VX_DF_IMAGE_VIRT); }
vx_reference mkVirtPyrOrb(vx_context, vx_graph g)  { return (vx_reference)vxCreateVirtualPyramid(g, 3, VX_SCALE_PYRAMID_ORB, 0, 0, VX_DF_IMAGE_VIRT); }
vx_reference mkVirtPyrOdd(vx_context, vx_graph g)  { return (vx_reference)vxCreateVirtualPyramid(g, 3, 0.75f, 0, 0, VX_DF_IMAGE_VIRT); }
vx_reference mkArr(vx_context c, vx_graph)         { return (vx_reference)vxCreateArray(c, VX_TYPE_KEYPOINT, 100); }
vx_reference mkVirtArr(vx_context, vx_graph g)     { return (vx_reference)vxCreateVirtualArray(g, 0, 0); }
vx_reference mkObjArr(vx_context c, vx_graph)
{
    vx_image e = vxCreateImage(c, W, H, VX_DF_IMAGE_U8);
    vx_object_array oa = vxCreateObjectArray(c, (vx_reference)e, 3);
    vxReleaseImage(&e);
    return (vx_reference)oa;
}
vx_reference mkVirtObjArr(vx_context c, vx_graph g)
{
    vx_image e = vxCreateImage(c, W, H, VX_DF_IMAGE_U8);
    vx_object_array oa = vxCreateVirtualObjectArray(g, (vx_reference)e, 3);
    vxReleaseImage(&e);
    return (vx_reference)oa;
}
vx_reference mkScalar(vx_context c, vx_graph)      { vx_uint32 v = 0; return (vx_reference)vxCreateScalar(c, VX_TYPE_UINT32, &v); }
vx_reference mkMatrix(vx_context c, vx_graph)      { return (vx_reference)vxCreateMatrix(c, VX_TYPE_FLOAT32, 2, 3); }
vx_reference mkThr(vx_context c, vx_graph)         { return (vx_reference)vxCreateThresholdForImage(c, VX_THRESHOLD_TYPE_BINARY, VX_DF_IMAGE_U8, VX_DF_IMAGE_U8); }
vx_reference mkTensor(vx_context c, vx_graph)      { vx_size d[2] = { 4, 3 }; return (vx_reference)vxCreateTensor(c, 2, d, VX_TYPE_INT16, 0); }
vx_reference mkVirtTensor(vx_context, vx_graph g)  { vx_size d[2] = { 4, 3 }; return (vx_reference)vxCreateVirtualTensor(g, 2, d, VX_TYPE_INT16, 0); }
vx_reference mkDist(vx_context c, vx_graph)        { return (vx_reference)vxCreateDistribution(c, 16, 0, 256); }
vx_reference mkLut(vx_context c, vx_graph)         { return (vx_reference)vxCreateLUT(c, VX_TYPE_UINT8, 256); }
vx_reference mkRemap(vx_context c, vx_graph)       { return (vx_reference)vxCreateRemap(c, W, H, W, H); }
vx_reference mkDelay(vx_context c, vx_graph)
{
    vx_image e = vxCreateImage(c, W, H, VX_DF_IMAGE_U8);
    vx_delay d = vxCreateDelay(c, (vx_reference)e, 2);
    vxReleaseImage(&e);
    return (vx_reference)d;
}

enum Expect { E_FAIL = 0, E_OK = 1, E_ANY = 2 };
struct Case {
    const char *name;
    vx_enum paramType;   // declared type of the kernel's output parameter
    vx_reference (*make)(vx_context, vx_graph);
    void (*meta)(vx_meta_format, vx_reference);
    Expect expect;
};

const Case kCases[] = {
    { "image ok",                    VX_TYPE_IMAGE, mkImage, imgOk, E_OK },
    { "image valid-rect callback",   VX_TYPE_IMAGE, mkImage, imgValidRect, E_OK },
    { "image format mismatch",       VX_TYPE_IMAGE, mkImage, imgBadFormat, E_FAIL },
    { "image width mismatch",        VX_TYPE_IMAGE, mkImage, imgBadWidth, E_FAIL },
    { "image height mismatch",       VX_TYPE_IMAGE, mkImage, imgBadHeight, E_FAIL },
    { "image no meta",               VX_TYPE_IMAGE, mkImage, nothing, E_FAIL },
    { "virtual image filled in",     VX_TYPE_IMAGE, mkVirtImage, imgOk, E_OK },
    { "virtual image format only",   VX_TYPE_IMAGE, mkVirtImageSized, imgOk, E_OK },
    { "virtual image no meta",       VX_TYPE_IMAGE, mkVirtImage, nothing, E_FAIL },
#if CE_HAVE_HIP
    { "user GPU buffer on a non-virtual image", VX_TYPE_IMAGE, mkImage, imgUserBuffer, E_FAIL },
    { "user GPU buffer on a virtual image",     VX_TYPE_IMAGE, mkVirtImage, imgUserBuffer, E_ANY },
#endif
    { "pyramid ok",                  VX_TYPE_PYRAMID, mkPyr, pyrOk, E_OK },
    { "pyramid levels mismatch",     VX_TYPE_PYRAMID, mkPyr, pyrBadLevels, E_FAIL },
    { "pyramid scale mismatch",      VX_TYPE_PYRAMID, mkPyr, pyrBadScale, E_FAIL },
    { "pyramid format mismatch",     VX_TYPE_PYRAMID, mkPyr, pyrBadFormat, E_FAIL },
    { "pyramid width mismatch",      VX_TYPE_PYRAMID, mkPyr, pyrBadWidth, E_FAIL },
    { "virtual pyramid filled in",   VX_TYPE_PYRAMID, mkVirtPyr, pyrOk, E_OK },
    { "virtual ORB pyramid",         VX_TYPE_PYRAMID, mkVirtPyrOrb, pyrOrb, E_OK },
    { "virtual 0.75 pyramid",        VX_TYPE_PYRAMID, mkVirtPyrOdd, pyrOdd, E_ANY },
    { "array ok",                    VX_TYPE_ARRAY, mkArr, arrOk, E_OK },
    { "array capacity unspecified",  VX_TYPE_ARRAY, mkArr, arrNoCapacity, E_OK },
    { "array item type mismatch",    VX_TYPE_ARRAY, mkArr, arrBadType, E_FAIL },
    { "array capacity too big",      VX_TYPE_ARRAY, mkArr, arrTooBig, E_FAIL },
    { "virtual array filled in",     VX_TYPE_ARRAY, mkVirtArr, arrOk, E_OK },
    { "virtual array no capacity",   VX_TYPE_ARRAY, mkVirtArr, arrNoCapacity, E_FAIL },
    { "object array ok",             VX_TYPE_OBJECT_ARRAY, mkObjArr, oaOk, E_OK },
    { "object array type mismatch",  VX_TYPE_OBJECT_ARRAY, mkObjArr, oaBadType, E_FAIL },
    { "object array too many",       VX_TYPE_OBJECT_ARRAY, mkObjArr, oaTooMany, E_FAIL },
    { "virtual object array",        VX_TYPE_OBJECT_ARRAY, mkVirtObjArr, oaOk, E_OK },
    { "scalar ok",                   VX_TYPE_SCALAR, mkScalar, scOk, E_OK },
    { "scalar type mismatch",        VX_TYPE_SCALAR, mkScalar, scBad, E_FAIL },
    { "matrix ok",                   VX_TYPE_MATRIX, mkMatrix, matOk, E_OK },
    { "matrix type mismatch",        VX_TYPE_MATRIX, mkMatrix, matBadType, E_FAIL },
    { "matrix columns mismatch",     VX_TYPE_MATRIX, mkMatrix, matBadCols, E_FAIL },
    { "matrix rows mismatch",        VX_TYPE_MATRIX, mkMatrix, matBadRows, E_FAIL },
    { "threshold ok",                VX_TYPE_THRESHOLD, mkThr, thrOk, E_OK },
    { "threshold type mismatch",     VX_TYPE_THRESHOLD, mkThr, thrBad, E_FAIL },
    { "tensor ok",                   VX_TYPE_TENSOR, mkTensor, tenOk, E_OK },
    { "virtual tensor ok",           VX_TYPE_TENSOR, mkVirtTensor, tenOk, E_OK },
    { "tensor dims mismatch",        VX_TYPE_TENSOR, mkTensor, tenBadDims, E_FAIL },
    { "tensor rank mismatch",        VX_TYPE_TENSOR, mkTensor, tenBadNum, E_FAIL },
    { "tensor data type mismatch",   VX_TYPE_TENSOR, mkTensor, tenBadType, E_FAIL },
    { "tensor fixed point mismatch", VX_TYPE_TENSOR, mkTensor, tenBadFp, E_FAIL },
    { "distribution",                VX_TYPE_DISTRIBUTION, mkDist, distOk, E_OK },
    { "lut",                         VX_TYPE_LUT, mkLut, lutOk, E_OK },
    { "remap",                       VX_TYPE_REMAP, mkRemap, remapOk, E_OK },
    { "reference param: lut",        VX_TYPE_REFERENCE, mkLut, nothing, E_OK },
    { "reference param: image",      VX_TYPE_REFERENCE, mkImage, imgOk, E_OK },
    { "reference param: delay",      VX_TYPE_REFERENCE, mkDelay, nothing, E_FAIL },
};

// ---- legacy vxAddKernel validators ----
int g_inputMode = 0, g_outputMode = 0;
vx_status VX_CALLBACK legacyInput(vx_node, vx_uint32) { return g_inputMode ? VX_ERROR_INVALID_VALUE : VX_SUCCESS; }
vx_status VX_CALLBACK legacyOutput(vx_node, vx_uint32, vx_meta_format m)
{
    if (g_outputMode == 1) return VX_ERROR_INVALID_FORMAT;
    setAttr<vx_df_image>(m, VX_IMAGE_FORMAT, g_outputMode == 2 ? VX_DF_IMAGE_U16 : VX_DF_IMAGE_U8);
    setAttr<vx_uint32>(m, VX_IMAGE_WIDTH, W);
    setAttr<vx_uint32>(m, VX_IMAGE_HEIGHT, H);
    return VX_SUCCESS;
}

} // namespace

void section_verify_errors()
{
    vx_context ctx = ceCreateContext();
    CHECK_REF(ctx);

    // one user kernel per declared output type
    std::vector<std::pair<vx_enum, vx_kernel>> kernels;
    auto kernelFor = [&](vx_enum type) -> vx_kernel {
        for (auto &k : kernels) if (k.first == type) return k.second;
        vx_enum id = 0;
        vxAllocateUserKernelId(ctx, &id);
        char name[64]; snprintf(name, sizeof(name), "ce.verr.0x%x", type);
        vx_kernel k = vxAddUserKernel(ctx, name, id, nopKernel, 1, caseValidate, nullptr, nullptr);
        vxAddParameterToKernel(k, 0, VX_OUTPUT, type, VX_PARAMETER_STATE_REQUIRED);
        vxFinalizeKernel(k);
        kernels.push_back({ type, k });
        return k;
    };

    for (const Case &c : kCases) {
        vx_kernel k = kernelFor(c.paramType);
        CHECK_REF(k);
        vx_graph g = vxCreateGraph(ctx);
        vx_reference obj = c.make(ctx, g);
        CHECK(vxGetStatus(obj) == VX_SUCCESS, "%s: object (%d)", c.name, (int)vxGetStatus(obj));
        vx_node n = vxCreateGenericNode(g, k);
        vx_status s = vxSetParameterByIndex(n, 0, obj);
        CHECK(s == VX_SUCCESS, "%s: set parameter -> %d", c.name, s);
        g_setMeta = c.meta;
        s = vxVerifyGraph(g);
        g_setMeta = nullptr;
        if (c.expect == E_OK) {
            CHECK(s == VX_SUCCESS, "%s: verify -> %d (expected success)", c.name, s);
            if (s == VX_SUCCESS) CHECK_OK(vxProcessGraph(g));
        }
        else if (c.expect == E_FAIL) {
            CHECK(s != VX_SUCCESS, "%s: verify unexpectedly succeeded", c.name);
        }
        if (g_verbose) printf("  %-40s verify -> %d\n", c.name, s);
        // the virtual objects took the meta values
        if (s == VX_SUCCESS && c.make == mkVirtImage) {
            vx_df_image f = 0; vx_uint32 w = 0;
            vxQueryImage((vx_image)obj, VX_IMAGE_FORMAT, &f, sizeof(f));
            vxQueryImage((vx_image)obj, VX_IMAGE_WIDTH, &w, sizeof(w));
            CHECK(f == VX_DF_IMAGE_U8 && w == W, "%s: virtual image is %4.4s width %u", c.name, (char *)&f, w);
        }
        if (s == VX_SUCCESS && c.make == mkVirtArr) {
            vx_enum t = 0; vx_size cap = 0;
            vxQueryArray((vx_array)obj, VX_ARRAY_ITEMTYPE, &t, sizeof(t));
            vxQueryArray((vx_array)obj, VX_ARRAY_CAPACITY, &cap, sizeof(cap));
            CHECK(t == VX_TYPE_KEYPOINT && cap == 10, "%s: virtual array type 0x%x capacity %zu", c.name, t, (size_t)cap);
        }
        if (s == VX_SUCCESS && c.make == mkVirtPyr) {
            vx_uint32 w = 0;
            vxQueryPyramid((vx_pyramid)obj, VX_PYRAMID_WIDTH, &w, sizeof(w));
            CHECK(w == W, "%s: virtual pyramid width %u", c.name, w);
        }
        if (s == VX_SUCCESS && c.meta == imgValidRect) {
            vx_rectangle_t r = {};
            vxGetValidRegionImage((vx_image)obj, &r);
            CHECK(r.start_x == 2 && r.end_x == W - 2, "%s: valid region %u..%u", c.name, r.start_x, r.end_x);
        }
        vxReleaseNode(&n);
        vxReleaseReference(&obj);
        vxReleaseGraph(&g);
    }

    // a node with its required argument missing
    {
        vx_graph g = vxCreateGraph(ctx);
        vx_node n = vxCreateGenericNode(g, kernelFor(VX_TYPE_IMAGE));
        CHECK_FAIL(vxVerifyGraph(g));
        vxReleaseNode(&n);
        vxReleaseGraph(&g);
    }

    // legacy vxAddKernel: input/output validators instead of a kernel validator
    {
        vx_enum id = 0;
        vxAllocateUserKernelId(ctx, &id);
        vx_kernel k = vxAddKernel(ctx, "ce.verr.legacy", id, nopKernel, 2, legacyInput, legacyOutput, nullptr, nullptr);
        CHECK_REF(k);
        CHECK_OK(vxAddParameterToKernel(k, 0, VX_INPUT, VX_TYPE_IMAGE, VX_PARAMETER_STATE_REQUIRED));
        CHECK_OK(vxAddParameterToKernel(k, 1, VX_OUTPUT, VX_TYPE_IMAGE, VX_PARAMETER_STATE_REQUIRED));
        CHECK_OK(vxFinalizeKernel(k));
        const struct { int in, out; Expect e; const char *what; } modes[] = {
            { 0, 0, E_OK, "validators accept" },
            { 1, 0, E_FAIL, "input validator rejects" },
            { 0, 1, E_FAIL, "output validator rejects" },
            { 0, 2, E_FAIL, "output validator returns another format" },
        };
        for (auto &m : modes) {
            g_inputMode = m.in; g_outputMode = m.out;
            vx_graph g = vxCreateGraph(ctx);
            vx_image a = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8);
            vx_image b = vxCreateVirtualImage(g, 0, 0, VX_DF_IMAGE_VIRT);
            vx_image c = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8);
            vx_node n = vxCreateGenericNode(g, k);
            vxSetParameterByIndex(n, 0, (vx_reference)a);
            vxSetParameterByIndex(n, 1, (vx_reference)b);
            vx_node n2 = vxNotNode(g, b, c);
            vx_status s = vxVerifyGraph(g);
            if (m.e == E_OK) { CHECK(s == VX_SUCCESS, "legacy kernel, %s: verify -> %d", m.what, s); if (!s) CHECK_OK(vxProcessGraph(g)); }
            else CHECK(s != VX_SUCCESS, "legacy kernel, %s: verify unexpectedly succeeded", m.what);
            vxReleaseNode(&n); vxReleaseNode(&n2);
            vxReleaseImage(&a); vxReleaseImage(&b); vxReleaseImage(&c);
            vxReleaseGraph(&g);
        }
        g_inputMode = g_outputMode = 0;
        vxRemoveKernel(k);
    }

    for (auto &k : kernels) vxRemoveKernel(k.second);
    vxReleaseContext(&ctx);
}
