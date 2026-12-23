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

// Section "user_kernel": user kernels that exercise
//  - vxSetMetaFormatFromReference / vxSetMetaFormatAttribute / vxQueryMetaFormatAttribute for every
//    object type (image, array, object array, remap, LUT, threshold, distribution, pyramid, scalar,
//    matrix, tensor), including wrong-type and wrong-size queries and the valid-rectangle callback,
//  - vxSetKernelAttribute for every standard and AMD attribute, before and after vxFinalizeKernel,
//  - the AMD node-regeneration callback (the user node is replaced by built-in nodes),
//  - a GPU-capable user kernel (query-target-support callback, GPU buffer access, a GPU-buffer-update
//    callback and an output with VX_IMAGE_ATTRIBUTE_AMD_ENABLE_USER_BUFFER_GPU).
#include "coverage_extended.h"
#include <VX/vx_khr_pipelining.h>
#if CE_HAVE_HIP
#include <hip/hip_runtime_api.h>
#endif

namespace {

enum { KI_IMAGE, KI_ARRAY, KI_OBJARR, KI_REMAP, KI_LUT, KI_THRESHOLD, KI_DIST, KI_PYRAMID, KI_SCALAR, KI_MATRIX, KI_TENSOR, KI_COUNT };
const vx_enum kTypes[KI_COUNT] = { VX_TYPE_IMAGE, VX_TYPE_ARRAY, VX_TYPE_OBJECT_ARRAY, VX_TYPE_REMAP, VX_TYPE_LUT, VX_TYPE_THRESHOLD,
                                   VX_TYPE_DISTRIBUTION, VX_TYPE_PYRAMID, VX_TYPE_SCALAR, VX_TYPE_MATRIX, VX_TYPE_TENSOR };

// results collected inside the validators (CHECK() is not thread/callback safe to report from there)
struct MetaResults { int ok = 0, bad = 0; std::string first_bad; };
MetaResults g_meta;
#define META_EXPECT(cond, what) do { if (cond) g_meta.ok++; else { if (!g_meta.bad++) g_meta.first_bad = what; } } while (0)

vx_status VX_CALLBACK validRect(vx_node, vx_uint32, const vx_rectangle_t *const *, vx_rectangle_t *const *out)
{
    out[0]->start_x = 1; out[0]->start_y = 1; out[0]->end_x = 31; out[0]->end_y = 23;
    return VX_SUCCESS;
}

// query every attribute of a meta format and compare it with the reference it was set from
void checkMeta(vx_meta_format m, vx_reference ref, vx_enum type)
{
    vx_status s;
    switch (type) {
    case VX_TYPE_IMAGE: {
        vx_uint32 w, h, w2 = 0, h2 = 0; vx_df_image f, f2 = 0;
        vxQueryImage((vx_image)ref, VX_IMAGE_WIDTH, &w, sizeof(w)); vxQueryImage((vx_image)ref, VX_IMAGE_HEIGHT, &h, sizeof(h));
        vxQueryImage((vx_image)ref, VX_IMAGE_FORMAT, &f, sizeof(f));
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_IMAGE_WIDTH, &w2, sizeof(w2)) == VX_SUCCESS && w2 == w, "image width");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_IMAGE_HEIGHT, &h2, sizeof(h2)) == VX_SUCCESS && h2 == h, "image height");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_IMAGE_FORMAT, &f2, sizeof(f2)) == VX_SUCCESS && f2 == f, "image format");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_IMAGE_WIDTH, &w2, 2) != VX_SUCCESS, "image width wrong size");
        vx_kernel_image_valid_rectangle_f cb = nullptr;
        s = vxQueryMetaFormatAttribute(m, VX_VALID_RECT_CALLBACK, &cb, sizeof(cb));
        META_EXPECT(s == VX_SUCCESS, "valid rect callback query");
        break; }
    case VX_TYPE_ARRAY: {
        vx_size cap, cap2 = 0; vx_enum it, it2 = 0;
        vxQueryArray((vx_array)ref, VX_ARRAY_CAPACITY, &cap, sizeof(cap)); vxQueryArray((vx_array)ref, VX_ARRAY_ITEMTYPE, &it, sizeof(it));
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_ARRAY_CAPACITY, &cap2, sizeof(cap2)) == VX_SUCCESS && cap2 == cap, "array capacity");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_ARRAY_ITEMTYPE, &it2, sizeof(it2)) == VX_SUCCESS && it2 == it, "array itemtype");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_IMAGE_WIDTH, &cap2, sizeof(vx_uint32)) != VX_SUCCESS, "image attr on array meta");
        break; }
    case VX_TYPE_OBJECT_ARRAY: {
        vx_size n, n2 = 0; vx_enum it, it2 = 0;
        vxQueryObjectArray((vx_object_array)ref, VX_OBJECT_ARRAY_NUMITEMS, &n, sizeof(n));
        vxQueryObjectArray((vx_object_array)ref, VX_OBJECT_ARRAY_ITEMTYPE, &it, sizeof(it));
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_OBJECT_ARRAY_NUMITEMS, &n2, sizeof(n2)) == VX_SUCCESS && n2 == n, "objarr numitems");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_OBJECT_ARRAY_ITEMTYPE, &it2, sizeof(it2)) == VX_SUCCESS && it2 == it, "objarr itemtype");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_ARRAY_CAPACITY, &n2, sizeof(n2)) != VX_SUCCESS, "array attr on objarr meta");
        break; }
    case VX_TYPE_REMAP: {
        vx_uint32 v[4], v2[4] = { 0 };
        const vx_enum a[4] = { VX_REMAP_SOURCE_WIDTH, VX_REMAP_SOURCE_HEIGHT, VX_REMAP_DESTINATION_WIDTH, VX_REMAP_DESTINATION_HEIGHT };
        for (int i = 0; i < 4; i++) {
            vxQueryRemap((vx_remap)ref, a[i], &v[i], sizeof(v[i]));
            META_EXPECT(vxQueryMetaFormatAttribute(m, a[i], &v2[i], sizeof(v2[i])) == VX_SUCCESS && v2[i] == v[i], "remap attr");
        }
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_LUT_TYPE, &v2[0], sizeof(vx_enum)) != VX_SUCCESS, "lut attr on remap meta");
        break; }
    case VX_TYPE_LUT: {
        vx_enum t, t2 = 0; vx_size c, c2 = 0;
        vxQueryLUT((vx_lut)ref, VX_LUT_TYPE, &t, sizeof(t)); vxQueryLUT((vx_lut)ref, VX_LUT_COUNT, &c, sizeof(c));
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_LUT_TYPE, &t2, sizeof(t2)) == VX_SUCCESS && t2 == t, "lut type");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_LUT_COUNT, &c2, sizeof(c2)) == VX_SUCCESS && c2 == c, "lut count");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_THRESHOLD_TYPE, &t2, sizeof(t2)) != VX_SUCCESS, "threshold attr on lut meta");
        break; }
    case VX_TYPE_THRESHOLD: {
        vx_enum t, t2 = 0;
        vx_size bins = 0;
        vxQueryThreshold((vx_threshold)ref, VX_THRESHOLD_TYPE, &t, sizeof(t));
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_THRESHOLD_TYPE, &t2, sizeof(t2)) == VX_SUCCESS && t2 == t, "threshold type");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_DISTRIBUTION_BINS, &bins, sizeof(bins)) != VX_SUCCESS, "dist attr on threshold meta");
        break; }
    case VX_TYPE_DISTRIBUTION: {
        vx_size b, b2 = 0; vx_int32 o, o2 = -1; vx_uint32 r, r2 = 0;
        vxQueryDistribution((vx_distribution)ref, VX_DISTRIBUTION_BINS, &b, sizeof(b));
        vxQueryDistribution((vx_distribution)ref, VX_DISTRIBUTION_OFFSET, &o, sizeof(o));
        vxQueryDistribution((vx_distribution)ref, VX_DISTRIBUTION_RANGE, &r, sizeof(r));
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_DISTRIBUTION_BINS, &b2, sizeof(b2)) == VX_SUCCESS && b2 == b, "dist bins");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_DISTRIBUTION_OFFSET, &o2, sizeof(o2)) == VX_SUCCESS && o2 == o, "dist offset");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_DISTRIBUTION_RANGE, &r2, sizeof(r2)) == VX_SUCCESS && r2 == r, "dist range");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_PYRAMID_LEVELS, &b2, sizeof(b2)) != VX_SUCCESS, "pyr attr on dist meta");
        break; }
    case VX_TYPE_PYRAMID: {
        vx_df_image f, f2 = 0; vx_uint32 w, h, w2 = 0, h2 = 0; vx_size l, l2 = 0; vx_float32 sc, sc2 = 0;
        vxQueryPyramid((vx_pyramid)ref, VX_PYRAMID_FORMAT, &f, sizeof(f)); vxQueryPyramid((vx_pyramid)ref, VX_PYRAMID_WIDTH, &w, sizeof(w));
        vxQueryPyramid((vx_pyramid)ref, VX_PYRAMID_HEIGHT, &h, sizeof(h)); vxQueryPyramid((vx_pyramid)ref, VX_PYRAMID_LEVELS, &l, sizeof(l));
        vxQueryPyramid((vx_pyramid)ref, VX_PYRAMID_SCALE, &sc, sizeof(sc));
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_PYRAMID_FORMAT, &f2, sizeof(f2)) == VX_SUCCESS && f2 == f, "pyr format");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_PYRAMID_WIDTH, &w2, sizeof(w2)) == VX_SUCCESS && w2 == w, "pyr width");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_PYRAMID_HEIGHT, &h2, sizeof(h2)) == VX_SUCCESS && h2 == h, "pyr height");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_PYRAMID_LEVELS, &l2, sizeof(l2)) == VX_SUCCESS && l2 == l, "pyr levels");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_PYRAMID_SCALE, &sc2, sizeof(sc2)) == VX_SUCCESS && sc2 == sc, "pyr scale");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_SCALAR_TYPE, &f2, sizeof(vx_enum)) != VX_SUCCESS, "scalar attr on pyr meta");
        break; }
    case VX_TYPE_SCALAR: {
        vx_enum t, t2 = 0;
        vxQueryScalar((vx_scalar)ref, VX_SCALAR_TYPE, &t, sizeof(t));
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_SCALAR_TYPE, &t2, sizeof(t2)) == VX_SUCCESS && t2 == t, "scalar type");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_MATRIX_TYPE, &t2, sizeof(t2)) != VX_SUCCESS, "matrix attr on scalar meta");
        break; }
    case VX_TYPE_MATRIX: {
        vx_enum t, t2 = 0; vx_size c, r, c2 = 0, r2 = 0;
        vxQueryMatrix((vx_matrix)ref, VX_MATRIX_TYPE, &t, sizeof(t)); vxQueryMatrix((vx_matrix)ref, VX_MATRIX_COLUMNS, &c, sizeof(c));
        vxQueryMatrix((vx_matrix)ref, VX_MATRIX_ROWS, &r, sizeof(r));
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_MATRIX_TYPE, &t2, sizeof(t2)) == VX_SUCCESS && t2 == t, "matrix type");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_MATRIX_COLUMNS, &c2, sizeof(c2)) == VX_SUCCESS && c2 == c, "matrix columns");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_MATRIX_ROWS, &r2, sizeof(r2)) == VX_SUCCESS && r2 == r, "matrix rows");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_TENSOR_DATA_TYPE, &t2, sizeof(t2)) != VX_SUCCESS, "tensor attr on matrix meta");
        break; }
    case VX_TYPE_TENSOR: {
        vx_size nd, nd2 = 0, dims[4] = { 0 }, dims2[4] = { 0 }; vx_enum dt, dt2 = 0; vx_int8 fp, fp2 = 0;
        vxQueryTensor((vx_tensor)ref, VX_TENSOR_NUMBER_OF_DIMS, &nd, sizeof(nd));
        vxQueryTensor((vx_tensor)ref, VX_TENSOR_DIMS, dims, nd * sizeof(vx_size));
        vxQueryTensor((vx_tensor)ref, VX_TENSOR_DATA_TYPE, &dt, sizeof(dt));
        vxQueryTensor((vx_tensor)ref, VX_TENSOR_FIXED_POINT_POSITION, &fp, sizeof(fp));
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_TENSOR_NUMBER_OF_DIMS, &nd2, sizeof(nd2)) == VX_SUCCESS && nd2 == nd, "tensor ndims");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_TENSOR_DIMS, dims2, nd * sizeof(vx_size)) == VX_SUCCESS && !memcmp(dims, dims2, nd * sizeof(vx_size)), "tensor dims");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_TENSOR_DATA_TYPE, &dt2, sizeof(dt2)) == VX_SUCCESS && dt2 == dt, "tensor type");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_TENSOR_FIXED_POINT_POSITION, &fp2, sizeof(fp2)) == VX_SUCCESS && fp2 == fp, "tensor fixed point");
        META_EXPECT(vxQueryMetaFormatAttribute(m, VX_IMAGE_FORMAT, &dt2, sizeof(vx_df_image)) != VX_SUCCESS, "image attr on tensor meta");
        break; }
    }
    META_EXPECT(vxQueryMetaFormatAttribute(m, VX_ATTRIBUTE_BASE(VX_ID_KHRONOS, VX_TYPE_META_FORMAT) + 0x7F, &type, sizeof(type)) != VX_SUCCESS, "unknown attribute");
    META_EXPECT(vxQueryMetaFormatAttribute(m, VX_IMAGE_WIDTH, nullptr, sizeof(vx_uint32)) != VX_SUCCESS, "null pointer");
}

// copy every attribute from ref into the meta format one attribute at a time
void setMetaByAttribute(vx_meta_format m, vx_reference ref, vx_enum type)
{
    switch (type) {
    case VX_TYPE_IMAGE: {
        vx_uint32 w, h; vx_df_image f; vx_bool user = vx_false_e;
        vxQueryImage((vx_image)ref, VX_IMAGE_WIDTH, &w, sizeof(w)); vxQueryImage((vx_image)ref, VX_IMAGE_HEIGHT, &h, sizeof(h));
        vxQueryImage((vx_image)ref, VX_IMAGE_FORMAT, &f, sizeof(f));
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_IMAGE_FORMAT, &f, sizeof(f)) == VX_SUCCESS, "set image format");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_IMAGE_WIDTH, &w, sizeof(w)) == VX_SUCCESS, "set image width");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_IMAGE_HEIGHT, &h, sizeof(h)) == VX_SUCCESS, "set image height");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_IMAGE_HEIGHT, &h, 1) != VX_SUCCESS, "set image height wrong size");
        vx_kernel_image_valid_rectangle_f cb = validRect;
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_VALID_RECT_CALLBACK, &cb, sizeof(cb)) == VX_SUCCESS, "set valid rect callback");
#if 1
        vxSetMetaFormatAttribute(m, VX_IMAGE_ATTRIBUTE_AMD_ENABLE_USER_BUFFER_GPU, &user, sizeof(user));
#endif
        break; }
    case VX_TYPE_ARRAY: {
        vx_size cap; vx_enum it;
        vxQueryArray((vx_array)ref, VX_ARRAY_CAPACITY, &cap, sizeof(cap)); vxQueryArray((vx_array)ref, VX_ARRAY_ITEMTYPE, &it, sizeof(it));
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_ARRAY_ITEMTYPE, &it, sizeof(it)) == VX_SUCCESS, "set array itemtype");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_ARRAY_CAPACITY, &cap, sizeof(cap)) == VX_SUCCESS, "set array capacity");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_IMAGE_FORMAT, &it, sizeof(vx_df_image)) != VX_SUCCESS, "set image attr on array meta");
        break; }
    case VX_TYPE_OBJECT_ARRAY: {
        vx_size n; vx_enum it;
        vxQueryObjectArray((vx_object_array)ref, VX_OBJECT_ARRAY_NUMITEMS, &n, sizeof(n));
        vxQueryObjectArray((vx_object_array)ref, VX_OBJECT_ARRAY_ITEMTYPE, &it, sizeof(it));
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_OBJECT_ARRAY_ITEMTYPE, &it, sizeof(it)) == VX_SUCCESS, "set objarr itemtype");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_OBJECT_ARRAY_NUMITEMS, &n, sizeof(n)) == VX_SUCCESS, "set objarr numitems");
        break; }
    case VX_TYPE_REMAP: {
        const vx_enum a[4] = { VX_REMAP_SOURCE_WIDTH, VX_REMAP_SOURCE_HEIGHT, VX_REMAP_DESTINATION_WIDTH, VX_REMAP_DESTINATION_HEIGHT };
        for (int i = 0; i < 4; i++) {
            vx_uint32 v; vxQueryRemap((vx_remap)ref, a[i], &v, sizeof(v));
            META_EXPECT(vxSetMetaFormatAttribute(m, a[i], &v, sizeof(v)) == VX_SUCCESS, "set remap attr");
        }
        break; }
    case VX_TYPE_LUT: {
        vx_enum t; vx_size c;
        vxQueryLUT((vx_lut)ref, VX_LUT_TYPE, &t, sizeof(t)); vxQueryLUT((vx_lut)ref, VX_LUT_COUNT, &c, sizeof(c));
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_LUT_TYPE, &t, sizeof(t)) == VX_SUCCESS, "set lut type");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_LUT_COUNT, &c, sizeof(c)) == VX_SUCCESS, "set lut count");
        break; }
    case VX_TYPE_THRESHOLD: {
        vx_enum t; vxQueryThreshold((vx_threshold)ref, VX_THRESHOLD_TYPE, &t, sizeof(t));
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_THRESHOLD_TYPE, &t, sizeof(t)) == VX_SUCCESS, "set threshold type");
        break; }
    case VX_TYPE_DISTRIBUTION: {
        vx_size b; vx_int32 o; vx_uint32 r, win;
        vxQueryDistribution((vx_distribution)ref, VX_DISTRIBUTION_BINS, &b, sizeof(b));
        vxQueryDistribution((vx_distribution)ref, VX_DISTRIBUTION_OFFSET, &o, sizeof(o));
        vxQueryDistribution((vx_distribution)ref, VX_DISTRIBUTION_RANGE, &r, sizeof(r));
        vxQueryDistribution((vx_distribution)ref, VX_DISTRIBUTION_WINDOW, &win, sizeof(win));
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_DISTRIBUTION_BINS, &b, sizeof(b)) == VX_SUCCESS, "set dist bins");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_DISTRIBUTION_OFFSET, &o, sizeof(o)) == VX_SUCCESS, "set dist offset");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_DISTRIBUTION_RANGE, &r, sizeof(r)) == VX_SUCCESS, "set dist range");
        vxSetMetaFormatAttribute(m, VX_DISTRIBUTION_WINDOW, &win, sizeof(win));
        break; }
    case VX_TYPE_PYRAMID: {
        vx_df_image f; vx_uint32 w, h; vx_size l; vx_float32 sc;
        vxQueryPyramid((vx_pyramid)ref, VX_PYRAMID_FORMAT, &f, sizeof(f)); vxQueryPyramid((vx_pyramid)ref, VX_PYRAMID_WIDTH, &w, sizeof(w));
        vxQueryPyramid((vx_pyramid)ref, VX_PYRAMID_HEIGHT, &h, sizeof(h)); vxQueryPyramid((vx_pyramid)ref, VX_PYRAMID_LEVELS, &l, sizeof(l));
        vxQueryPyramid((vx_pyramid)ref, VX_PYRAMID_SCALE, &sc, sizeof(sc));
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_PYRAMID_FORMAT, &f, sizeof(f)) == VX_SUCCESS, "set pyr format");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_PYRAMID_WIDTH, &w, sizeof(w)) == VX_SUCCESS, "set pyr width");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_PYRAMID_HEIGHT, &h, sizeof(h)) == VX_SUCCESS, "set pyr height");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_PYRAMID_LEVELS, &l, sizeof(l)) == VX_SUCCESS, "set pyr levels");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_PYRAMID_SCALE, &sc, sizeof(sc)) == VX_SUCCESS, "set pyr scale");
        break; }
    case VX_TYPE_SCALAR: {
        vx_enum t; vxQueryScalar((vx_scalar)ref, VX_SCALAR_TYPE, &t, sizeof(t));
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_SCALAR_TYPE, &t, sizeof(t)) == VX_SUCCESS, "set scalar type");
        break; }
    case VX_TYPE_MATRIX: {
        vx_enum t; vx_size c, r;
        vxQueryMatrix((vx_matrix)ref, VX_MATRIX_TYPE, &t, sizeof(t)); vxQueryMatrix((vx_matrix)ref, VX_MATRIX_COLUMNS, &c, sizeof(c));
        vxQueryMatrix((vx_matrix)ref, VX_MATRIX_ROWS, &r, sizeof(r));
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_MATRIX_TYPE, &t, sizeof(t)) == VX_SUCCESS, "set matrix type");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_MATRIX_COLUMNS, &c, sizeof(c)) == VX_SUCCESS, "set matrix columns");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_MATRIX_ROWS, &r, sizeof(r)) == VX_SUCCESS, "set matrix rows");
        break; }
    case VX_TYPE_TENSOR: {
        vx_size nd, dims[4] = { 0 }; vx_enum dt; vx_int8 fp;
        vxQueryTensor((vx_tensor)ref, VX_TENSOR_NUMBER_OF_DIMS, &nd, sizeof(nd));
        vxQueryTensor((vx_tensor)ref, VX_TENSOR_DIMS, dims, nd * sizeof(vx_size));
        vxQueryTensor((vx_tensor)ref, VX_TENSOR_DATA_TYPE, &dt, sizeof(dt));
        vxQueryTensor((vx_tensor)ref, VX_TENSOR_FIXED_POINT_POSITION, &fp, sizeof(fp));
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_TENSOR_NUMBER_OF_DIMS, &nd, sizeof(nd)) == VX_SUCCESS, "set tensor ndims");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_TENSOR_DIMS, dims, nd * sizeof(vx_size)) == VX_SUCCESS, "set tensor dims");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_TENSOR_DATA_TYPE, &dt, sizeof(dt)) == VX_SUCCESS, "set tensor type");
        META_EXPECT(vxSetMetaFormatAttribute(m, VX_TENSOR_FIXED_POINT_POSITION, &fp, sizeof(fp)) == VX_SUCCESS, "set tensor fixed point");
        break; }
    }
    META_EXPECT(vxSetMetaFormatAttribute(m, VX_ATTRIBUTE_BASE(VX_ID_KHRONOS, VX_TYPE_META_FORMAT) + 0x7F, &type, sizeof(type)) != VX_SUCCESS, "set unknown attribute");
}

// parameters: inputs 0..KI_COUNT-1, outputs KI_COUNT..2*KI_COUNT-1
vx_status VX_CALLBACK metaValidateFromRef(vx_node, const vx_reference params[], vx_uint32 num, vx_meta_format metas[])
{
    if (num != 2 * KI_COUNT) return VX_ERROR_INVALID_PARAMETERS;
    for (int i = 0; i < KI_COUNT; i++) {
        vx_status s = vxSetMetaFormatFromReference(metas[KI_COUNT + i], params[i]);
        if (kTypes[i] == VX_TYPE_TENSOR) {
            // KNOWN GAP (ROCm/MIVisionX#1946): vxSetMetaFormatFromReference has no VX_TYPE_TENSOR case (returns VX_ERROR_INVALID_REFERENCE),
            // although OpenVX 1.3 accepts any data object as the exemplar; set the tensor meta by attribute instead
            META_EXPECT(s == VX_ERROR_INVALID_REFERENCE || s == VX_SUCCESS, "set tensor meta from reference");
            if (s != VX_SUCCESS) setMetaByAttribute(metas[KI_COUNT + i], params[i], kTypes[i]);
        }
        else META_EXPECT(s == VX_SUCCESS, "set meta from reference");
        checkMeta(metas[KI_COUNT + i], params[i], kTypes[i]);
    }
    META_EXPECT(vxSetMetaFormatFromReference(metas[KI_COUNT], nullptr) != VX_SUCCESS, "set meta from null reference");
    return VX_SUCCESS;
}
vx_status VX_CALLBACK metaValidateByAttribute(vx_node, const vx_reference params[], vx_uint32 num, vx_meta_format metas[])
{
    if (num != 2 * KI_COUNT) return VX_ERROR_INVALID_PARAMETERS;
    for (int i = 0; i < KI_COUNT; i++) {
        setMetaByAttribute(metas[KI_COUNT + i], params[i], kTypes[i]);
        checkMeta(metas[KI_COUNT + i], params[i], kTypes[i]);
    }
    return VX_SUCCESS;
}
vx_status VX_CALLBACK nopKernel(vx_node, const vx_reference *, vx_uint32) { return VX_SUCCESS; }

struct MetaObjects {
    vx_reference in[KI_COUNT] = {}, out[KI_COUNT] = {};
    void create(vx_context ctx, vx_graph g, bool virtualOutputs) {
        vx_image ex = vxCreateImage(ctx, 16, 16, VX_DF_IMAGE_U8);
        vx_int32 iv = 3;
        vx_size dims[3] = { 4, 5, 6 };
        in[KI_IMAGE] = (vx_reference)vxCreateImage(ctx, 32, 24, VX_DF_IMAGE_U8);
        in[KI_ARRAY] = (vx_reference)vxCreateArray(ctx, VX_TYPE_KEYPOINT, 50);
        in[KI_OBJARR] = (vx_reference)vxCreateObjectArray(ctx, (vx_reference)ex, 2);
        in[KI_REMAP] = (vx_reference)vxCreateRemap(ctx, 16, 12, 32, 24);
        in[KI_LUT] = (vx_reference)vxCreateLUT(ctx, VX_TYPE_UINT8, 256);
        in[KI_THRESHOLD] = (vx_reference)vxCreateThresholdForImage(ctx, VX_THRESHOLD_TYPE_RANGE, VX_DF_IMAGE_U8, VX_DF_IMAGE_U8);
        in[KI_DIST] = (vx_reference)vxCreateDistribution(ctx, 16, 0, 256);
        in[KI_PYRAMID] = (vx_reference)vxCreatePyramid(ctx, 3, VX_SCALE_PYRAMID_HALF, 32, 24, VX_DF_IMAGE_U8);
        in[KI_SCALAR] = (vx_reference)vxCreateScalar(ctx, VX_TYPE_INT32, &iv);
        in[KI_MATRIX] = (vx_reference)vxCreateMatrix(ctx, VX_TYPE_FLOAT32, 3, 2);
        in[KI_TENSOR] = (vx_reference)vxCreateTensor(ctx, 3, dims, VX_TYPE_INT16, 8);
        for (int i = 0; i < KI_COUNT; i++) {
            if (virtualOutputs) {
                switch (i) {
                case KI_IMAGE: out[i] = (vx_reference)vxCreateVirtualImage(g, 0, 0, VX_DF_IMAGE_VIRT); continue;
                case KI_ARRAY: out[i] = (vx_reference)vxCreateVirtualArray(g, 0, 0); continue;
                case KI_PYRAMID: out[i] = (vx_reference)vxCreateVirtualPyramid(g, 3, VX_SCALE_PYRAMID_HALF, 0, 0, VX_DF_IMAGE_VIRT); continue;
                case KI_SCALAR: out[i] = (vx_reference)vxCreateVirtualScalar(g, VX_TYPE_INT32); continue;
                case KI_TENSOR: out[i] = (vx_reference)vxCreateVirtualTensor(g, 3, dims, VX_TYPE_INT16, 8); continue;
                case KI_DIST: out[i] = (vx_reference)vxCreateVirtualDistribution(g, 16, 0, 256); continue;
                case KI_LUT: out[i] = (vx_reference)vxCreateVirtualLUT(g, VX_TYPE_UINT8, 256); continue;
                case KI_REMAP: out[i] = (vx_reference)vxCreateVirtualRemap(g, 16, 12, 32, 24); continue;
                case KI_MATRIX: out[i] = (vx_reference)vxCreateVirtualMatrix(g, VX_TYPE_FLOAT32, 3, 2); continue;
                case KI_THRESHOLD: out[i] = (vx_reference)vxCreateVirtualThresholdForImage(g, VX_THRESHOLD_TYPE_RANGE, VX_DF_IMAGE_U8, VX_DF_IMAGE_U8); continue;
                case KI_OBJARR: out[i] = (vx_reference)vxCreateVirtualObjectArray(g, (vx_reference)ex, 2); continue;
                }
            }
            switch (i) {
            case KI_IMAGE: out[i] = (vx_reference)vxCreateImage(ctx, 32, 24, VX_DF_IMAGE_U8); break;
            case KI_ARRAY: out[i] = (vx_reference)vxCreateArray(ctx, VX_TYPE_KEYPOINT, 50); break;
            case KI_OBJARR: out[i] = (vx_reference)vxCreateObjectArray(ctx, (vx_reference)ex, 2); break;
            case KI_REMAP: out[i] = (vx_reference)vxCreateRemap(ctx, 16, 12, 32, 24); break;
            case KI_LUT: out[i] = (vx_reference)vxCreateLUT(ctx, VX_TYPE_UINT8, 256); break;
            case KI_THRESHOLD: out[i] = (vx_reference)vxCreateThresholdForImage(ctx, VX_THRESHOLD_TYPE_RANGE, VX_DF_IMAGE_U8, VX_DF_IMAGE_U8); break;
            case KI_DIST: out[i] = (vx_reference)vxCreateDistribution(ctx, 16, 0, 256); break;
            case KI_PYRAMID: out[i] = (vx_reference)vxCreatePyramid(ctx, 3, VX_SCALE_PYRAMID_HALF, 32, 24, VX_DF_IMAGE_U8); break;
            case KI_SCALAR: out[i] = (vx_reference)vxCreateScalar(ctx, VX_TYPE_INT32, &iv); break;
            case KI_MATRIX: out[i] = (vx_reference)vxCreateMatrix(ctx, VX_TYPE_FLOAT32, 3, 2); break;
            case KI_TENSOR: out[i] = (vx_reference)vxCreateTensor(ctx, 3, dims, VX_TYPE_INT16, 8); break;
            }
        }
        vxReleaseImage(&ex);
    }
    ~MetaObjects() { for (int i = 0; i < KI_COUNT; i++) { if (in[i]) vxReleaseReference(&in[i]); if (out[i]) vxReleaseReference(&out[i]); } }
};

vx_kernel addMetaKernel(vx_context ctx, const char *name, vx_enum id, vx_kernel_validate_f validate)
{
    vx_kernel k = vxAddUserKernel(ctx, name, id, nopKernel, 2 * KI_COUNT, validate, nullptr, nullptr);
    if (vxGetStatus((vx_reference)k) != VX_SUCCESS) return k;
    for (int i = 0; i < KI_COUNT; i++) vxAddParameterToKernel(k, i, VX_INPUT, kTypes[i], VX_PARAMETER_STATE_REQUIRED);
    for (int i = 0; i < KI_COUNT; i++) vxAddParameterToKernel(k, KI_COUNT + i, VX_OUTPUT, kTypes[i], VX_PARAMETER_STATE_REQUIRED);
    vxFinalizeKernel(k);
    return k;
}

void testMetaFormats(vx_context ctx)
{
    vx_enum lib = 0;
    CHECK_OK(vxAllocateUserKernelLibraryId(ctx, &lib));
    vx_enum id0 = 0, id1 = 0;
    CHECK_OK(vxAllocateUserKernelId(ctx, &id0));
    CHECK_OK(vxAllocateUserKernelId(ctx, &id1));
    vx_kernel kRef = addMetaKernel(ctx, "ce.meta.from_reference", id0, metaValidateFromRef);
    vx_kernel kAttr = addMetaKernel(ctx, "ce.meta.by_attribute", id1, metaValidateByAttribute);
    CHECK_REF(kRef); CHECK_REF(kAttr);
    for (vx_kernel k : { kRef, kAttr })
        for (bool virt : { false, true }) {
            g_meta = MetaResults();
            vx_graph g = vxCreateGraph(ctx);
            MetaObjects o; o.create(ctx, g, virt);
            vx_node n = vxCreateGenericNode(g, k);
            for (int i = 0; i < KI_COUNT; i++) { vxSetParameterByIndex(n, i, o.in[i]); vxSetParameterByIndex(n, KI_COUNT + i, o.out[i]); }
            vx_status s = vxVerifyGraph(g);
            // virtual object arrays/thresholds etc. may be rejected as outputs; the meta-format checks still ran
            if (!virt) CHECK(s == VX_SUCCESS, "meta kernel (%s, non-virtual outputs) verify -> %d", k == kRef ? "from-reference" : "by-attribute", (int)s);
            if (s == VX_SUCCESS) CHECK_OK(vxProcessGraph(g));
            CHECK(g_meta.ok > 40 && g_meta.bad == 0, "meta-format checks in the validator (%s, %s outputs): %d ok, %d bad, first bad: %s",
                  k == kRef ? "from-reference" : "by-attribute", virt ? "virtual" : "non-virtual", g_meta.ok, g_meta.bad, g_meta.first_bad.c_str());
            vxReleaseNode(&n);
            vxReleaseGraph(&g);
        }
    vxReleaseKernel(&kRef); vxReleaseKernel(&kAttr);
}

// ---------------------------------------------------------------------------------------------
// kernel attributes before and after finalize
vx_status VX_CALLBACK targetCpuGpu(vx_graph, vx_node, vx_bool, vx_uint32 &supported)
{
    supported = AGO_TARGET_AFFINITY_CPU | AGO_TARGET_AFFINITY_GPU;
    return VX_SUCCESS;
}
vx_status VX_CALLBACK targetCpuOnly(vx_graph, vx_node, vx_bool, vx_uint32 &supported)
{
    supported = AGO_TARGET_AFFINITY_CPU;
    return VX_SUCCESS;
}
vx_status VX_CALLBACK codegen(vx_node, const vx_reference[], vx_uint32, bool, char name[64], std::string &code, std::string &opts,
                              vx_uint32 &dim, vx_size gw[], vx_size lw[], vx_uint32 &mask, vx_uint32 &sz)
{
    strcpy(name, "ce_nop"); code = "__kernel void ce_nop() {}"; opts = ""; dim = 1; gw[0] = 1; lw[0] = 1; mask = 0; sz = 0;
    return VX_SUCCESS;
}
vx_status VX_CALLBACK globalWorkUpdate(vx_node, const vx_reference[], vx_uint32, vx_uint32, vx_size[], const vx_size[]) { return VX_SUCCESS; }
int g_gpu_buffer_updates = 0;
#if CE_HAVE_HIP
void *g_gpu_update_buffer = nullptr;   // device storage handed out by gpuBufferUpdate (freed by the test)
#endif
// GPU-buffer-update callback: called before a GPU node reads the virtual input (parameter 0) that the kernel owns;
// it must give that image its device memory (the library fails the input sync if hip_memory is still null)
vx_status VX_CALLBACK gpuBufferUpdate(vx_node, const vx_reference params[], vx_uint32 num)
{
    g_gpu_buffer_updates++;
#if CE_HAVE_HIP
    if (params && num > 0 && params[0]) {
        vx_uint32 w = 0, h = 0;
        vxQueryImage((vx_image)params[0], VX_IMAGE_WIDTH, &w, sizeof(w));
        vxQueryImage((vx_image)params[0], VX_IMAGE_HEIGHT, &h, sizeof(h));
        if (!g_gpu_update_buffer && hipMalloc(&g_gpu_update_buffer, (size_t)w * h) != hipSuccess) return VX_ERROR_NO_MEMORY;
        return vxSetImageAttribute((vx_image)params[0], VX_IMAGE_ATTRIBUTE_AMD_HIP_BUFFER, &g_gpu_update_buffer, sizeof(g_gpu_update_buffer));
    }
#endif
    return VX_SUCCESS;
}
vx_status VX_CALLBACK validateCopy(vx_node, const vx_reference params[], vx_uint32, vx_meta_format metas[])
{
    return vxSetMetaFormatFromReference(metas[1], params[0]);
}

void testKernelAttributes(vx_context ctx)
{
    vx_enum id = 0;
    CHECK_OK(vxAllocateUserKernelId(ctx, &id));
    vx_kernel k = vxAddUserKernel(ctx, "ce.attributes", id, nopKernel, 3, validateCopy, nullptr, nullptr);
    CHECK_REF(k);
    CHECK_OK(vxAddParameterToKernel(k, 0, VX_INPUT, VX_TYPE_IMAGE, VX_PARAMETER_STATE_REQUIRED));
    CHECK_OK(vxAddParameterToKernel(k, 1, VX_OUTPUT, VX_TYPE_IMAGE, VX_PARAMETER_STATE_REQUIRED));
    CHECK_OK(vxAddParameterToKernel(k, 2, VX_INPUT, VX_TYPE_SCALAR, VX_PARAMETER_STATE_OPTIONAL));
    vx_size lds = 64;
    vx_uint32 depth = 2, zero = 0;
    vx_bool yes = vx_true_e;
    void *fp = nullptr;
    struct { vx_enum attr; const void *ptr; vx_size size; bool ok_before; const char *what; } cases[] = {
        { VX_KERNEL_LOCAL_DATA_SIZE, &lds, sizeof(lds), true, "LOCAL_DATA_SIZE" },
        { VX_KERNEL_LOCAL_DATA_SIZE, &lds, 1, false, "LOCAL_DATA_SIZE wrong size" },
#if 1
        { VX_KERNEL_PIPEUP_OUTPUT_DEPTH, &depth, sizeof(depth), true, "PIPEUP_OUTPUT_DEPTH" },
        { VX_KERNEL_PIPEUP_OUTPUT_DEPTH, &zero, sizeof(zero), false, "PIPEUP_OUTPUT_DEPTH 0" },
        { VX_KERNEL_PIPEUP_INPUT_DEPTH, &depth, sizeof(depth), true, "PIPEUP_INPUT_DEPTH" },
        { VX_KERNEL_PIPEUP_INPUT_DEPTH, &zero, sizeof(zero), false, "PIPEUP_INPUT_DEPTH 0" },
#endif
        { VX_KERNEL_ATTRIBUTE_AMD_NODE_REGEN_CALLBACK, &fp, sizeof(fp), true, "NODE_REGEN_CALLBACK (null)" },
        { VX_KERNEL_ATTRIBUTE_AMD_OPENCL_GLOBAL_WORK_UPDATE_CALLBACK, &fp, sizeof(fp), true, "GLOBAL_WORK_UPDATE_CALLBACK (null)" },
        { VX_KERNEL_ATTRIBUTE_AMD_OPENCL_CODEGEN_CALLBACK, &fp, sizeof(fp), true, "OPENCL_CODEGEN_CALLBACK (null)" },
        { VX_KERNEL_ATTRIBUTE_AMD_QUERY_TARGET_SUPPORT, &fp, sizeof(fp), true, "QUERY_TARGET_SUPPORT (null)" },
        { VX_KERNEL_ATTRIBUTE_AMD_GPU_BUFFER_ACCESS_ENABLE, &yes, sizeof(yes), true, "GPU_BUFFER_ACCESS_ENABLE" },
        { VX_KERNEL_ATTRIBUTE_AMD_GPU_BUFFER_ACCESS_ENABLE, &yes, 1, false, "GPU_BUFFER_ACCESS_ENABLE wrong size" },
        { VX_ATTRIBUTE_BASE(VX_ID_AMD, VX_TYPE_KERNEL) + 0x7F, &yes, sizeof(yes), false, "unknown AMD kernel attribute" },
    };
    for (auto &c : cases) {
        vx_status s = vxSetKernelAttribute(k, c.attr, c.ptr, c.size);
        // the OpenCL-only attributes are accepted or ignored depending on the backend: only check the expected failures
        if (!c.ok_before) CHECK(s != VX_SUCCESS, "set %s before finalize unexpectedly succeeded", c.what);
        else if (c.attr == VX_KERNEL_LOCAL_DATA_SIZE || c.attr == VX_KERNEL_ATTRIBUTE_AMD_QUERY_TARGET_SUPPORT ||
                 c.attr == VX_KERNEL_ATTRIBUTE_AMD_NODE_REGEN_CALLBACK)
            CHECK(s == VX_SUCCESS, "set %s before finalize -> %d", c.what, (int)s);
    }
    CHECK_FAIL(vxSetKernelAttribute(k, VX_KERNEL_LOCAL_DATA_SIZE, nullptr, sizeof(vx_size)));
    // GPU-buffer-update callback: the parameter has to be a required input image
    AgoKernelGpuBufferUpdateInfo info = { gpuBufferUpdate, 1 };
    CHECK_FAIL(vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_GPU_BUFFER_UPDATE_CALLBACK, &info, sizeof(info)));   // output
    info.gpu_buffer_update_param_index = 2;
    CHECK_FAIL(vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_GPU_BUFFER_UPDATE_CALLBACK, &info, sizeof(info)));   // optional scalar
    info.gpu_buffer_update_param_index = 7;
    CHECK_FAIL(vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_GPU_BUFFER_UPDATE_CALLBACK, &info, sizeof(info)));   // out of range
    info.gpu_buffer_update_param_index = 0; info.gpu_buffer_update_callback_f = nullptr;
    CHECK_FAIL(vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_GPU_BUFFER_UPDATE_CALLBACK, &info, sizeof(info)));   // null callback
    info.gpu_buffer_update_callback_f = gpuBufferUpdate;
    vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_GPU_BUFFER_UPDATE_CALLBACK, &info, sizeof(info));               // valid
    vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_GPU_BUFFER_ACCESS_ENABLE, &yes, sizeof(yes));                   // after callback: refused
    CHECK_OK(vxFinalizeKernel(k));
    // after finalize every callback attribute is refused
    for (vx_enum a : { (vx_enum)VX_KERNEL_ATTRIBUTE_AMD_NODE_REGEN_CALLBACK, (vx_enum)VX_KERNEL_ATTRIBUTE_AMD_QUERY_TARGET_SUPPORT,
                       (vx_enum)VX_KERNEL_ATTRIBUTE_AMD_OPENCL_CODEGEN_CALLBACK, (vx_enum)VX_KERNEL_ATTRIBUTE_AMD_OPENCL_GLOBAL_WORK_UPDATE_CALLBACK })
        CHECK_FAIL(vxSetKernelAttribute(k, a, &fp, sizeof(fp)));
    CHECK_FAIL(vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_GPU_BUFFER_ACCESS_ENABLE, &yes, sizeof(yes)));
    CHECK_FAIL(vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_GPU_BUFFER_UPDATE_CALLBACK, &info, sizeof(info)));
    CHECK_FAIL(vxSetKernelAttribute(k, VX_KERNEL_PIPEUP_INPUT_DEPTH, &depth, sizeof(depth)));
    CHECK_FAIL(vxSetKernelAttribute(k, VX_KERNEL_PIPEUP_OUTPUT_DEPTH, &depth, sizeof(depth)));
    // the kernel's query attributes
    vx_size lds2 = 0; vx_uint32 np = 0; vx_char name[VX_MAX_KERNEL_NAME]; vx_enum kid = 0;
    CHECK_OK(vxQueryKernel(k, VX_KERNEL_LOCAL_DATA_SIZE, &lds2, sizeof(lds2)));
    CHECK(lds2 == lds, "kernel local data size %d", (int)lds2);
    CHECK_OK(vxQueryKernel(k, VX_KERNEL_PARAMETERS, &np, sizeof(np)));
    CHECK_OK(vxQueryKernel(k, VX_KERNEL_NAME, name, sizeof(name)));
    CHECK_OK(vxQueryKernel(k, VX_KERNEL_ENUM, &kid, sizeof(kid)));
    CHECK_FAIL(vxQueryKernel(k, VX_KERNEL_NAME, name, 4));
    CHECK_FAIL(vxQueryKernel(k, VX_ATTRIBUTE_BASE(VX_ID_KHRONOS, VX_TYPE_KERNEL) + 0x7F, &np, sizeof(np)));
    vxRemoveKernel(k);
}

// ---------------------------------------------------------------------------------------------
// node-regeneration callback: the user node is replaced by built-in nodes during graph optimization
int g_regen_calls = 0;
vx_status VX_CALLBACK regenAsNot(vx_node node, amd_drama_add_node_f add_node, vx_bool &replace_original)
{
    g_regen_calls++;
    vx_parameter p0 = vxGetParameterByIndex(node, 0), p1 = vxGetParameterByIndex(node, 1);
    vx_reference in = nullptr, out = nullptr;
    vxQueryParameter(p0, VX_PARAMETER_REF, &in, sizeof(in));
    vxQueryParameter(p1, VX_PARAMETER_REF, &out, sizeof(out));
    vx_reference params[2] = { in, out };
    vx_status s = add_node(node, VX_KERNEL_NOT, params, 2);
    replace_original = (s == VX_SUCCESS) ? vx_true_e : vx_false_e;
    vxReleaseReference(&in); vxReleaseReference(&out);
    vxReleaseParameter(&p0); vxReleaseParameter(&p1);
    return s;
}
vx_status VX_CALLBACK regenKeep(vx_node, amd_drama_add_node_f, vx_bool &replace_original)
{
    g_regen_calls++;
    replace_original = vx_false_e;
    return VX_SUCCESS;
}

void testRegenCallback(vx_context ctx)
{
    for (int variant = 0; variant < 2; variant++) {
        vx_enum id = 0;
        CHECK_OK(vxAllocateUserKernelId(ctx, &id));
        vx_kernel k = vxAddUserKernel(ctx, variant ? "ce.regen.keep" : "ce.regen.not", id, nopKernel, 2, validateCopy, nullptr, nullptr);
        CHECK_REF(k);
        vxAddParameterToKernel(k, 0, VX_INPUT, VX_TYPE_IMAGE, VX_PARAMETER_STATE_REQUIRED);
        vxAddParameterToKernel(k, 1, VX_OUTPUT, VX_TYPE_IMAGE, VX_PARAMETER_STATE_REQUIRED);
        amd_kernel_node_regen_callback_f cb = variant ? regenKeep : regenAsNot;
        CHECK_OK(vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_NODE_REGEN_CALLBACK, &cb, sizeof(cb)));
        CHECK_OK(vxFinalizeKernel(k));
        vx_graph g = vxCreateGraph(ctx);
        vx_image in = vxCreateImage(ctx, 32, 24, VX_DF_IMAGE_U8), out = vxCreateImage(ctx, 32, 24, VX_DF_IMAGE_U8);
        vx_pixel_value_t pv; memset(&pv, 0, sizeof(pv)); pv.U8 = 0x0F;
        vxSetImagePixelValues(in, &pv);
        vx_node n = vxCreateGenericNode(g, k);
        vxSetParameterByIndex(n, 0, (vx_reference)in); vxSetParameterByIndex(n, 1, (vx_reference)out);
        g_regen_calls = 0;
        CHECK_OK(vxVerifyGraph(g));
        CHECK(g_regen_calls > 0, "node-regen callback was called (%d)", g_regen_calls);
        CHECK_OK(vxProcessGraph(g));
        if (!variant) {   // the regenerated NOT node ran: 0x0F -> 0xF0
            vx_uint8 v = 0; vx_rectangle_t r = { 3, 3, 4, 4 }; vx_imagepatch_addressing_t a = { 1, 1, 1, 1 };
            vxCopyImagePatch(out, &r, 0, &a, &v, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
            CHECK(v == 0xF0, "regenerated NOT node output 0x%02x", v);
        }
        vxReleaseNode(&n); vxReleaseImage(&in); vxReleaseImage(&out); vxReleaseGraph(&g);
        vxRemoveKernel(k);
    }
}

// ---------------------------------------------------------------------------------------------
// GPU-capable user kernel: CPU/GPU target support, GPU buffer access, a GPU-buffer-update callback on
// a virtual input image, and an output produced into a user GPU buffer
int g_gpu_kernel_calls = 0, g_cpu_kernel_calls = 0;
vx_status VX_CALLBACK gpuCopyKernel(vx_node node, const vx_reference *params, vx_uint32)
{
    vx_enum aff = 0;
    AgoTargetAffinityInfo info; memset(&info, 0, sizeof(info));
    vxQueryNode(node, VX_NODE_ATTRIBUTE_AMD_AFFINITY, &info, sizeof(info));
    aff = info.device_type;
    void *hip_in = nullptr;
    vx_uint32 off = 0, stride = 0; vx_bool user = vx_false_e;
    vxQueryImage((vx_image)params[0], VX_IMAGE_ATTRIBUTE_AMD_HIP_BUFFER, &hip_in, sizeof(hip_in));
    vxQueryImage((vx_image)params[0], VX_IMAGE_ATTRIBUTE_AMD_GPU_BUFFER_OFFSET, &off, sizeof(off));
    vxQueryImage((vx_image)params[0], VX_IMAGE_ATTRIBUTE_AMD_GPU_BUFFER_STRIDE, &stride, sizeof(stride));
    vxQueryImage((vx_image)params[1], VX_IMAGE_ATTRIBUTE_AMD_ENABLE_USER_BUFFER_GPU, &user, sizeof(user));
    if (aff == AGO_TARGET_AFFINITY_GPU) {
        g_gpu_kernel_calls++;
        if (user) {   // hand the input's device buffer to the output (a zero-copy "copy")
            vxSetImageAttribute((vx_image)params[1], VX_IMAGE_ATTRIBUTE_AMD_HIP_BUFFER, &hip_in, sizeof(hip_in));
            vxSetImageAttribute((vx_image)params[1], VX_IMAGE_ATTRIBUTE_AMD_GPU_BUFFER_OFFSET, &off, sizeof(off));
        }
    }
    else g_cpu_kernel_calls++;
    return VX_SUCCESS;
}
vx_status VX_CALLBACK validateUserBuffer(vx_node, const vx_reference params[], vx_uint32, vx_meta_format metas[])
{
    vx_status s = vxSetMetaFormatFromReference(metas[1], params[0]);
    vx_bool yes = vx_true_e;
    vxSetMetaFormatAttribute(metas[1], VX_IMAGE_ATTRIBUTE_AMD_ENABLE_USER_BUFFER_GPU, &yes, sizeof(yes));
    return s;
}

void testGpuUserKernel(vx_context ctx)
{
    // 0: GPU buffer access + CPU/GPU target, 1: + output in a user GPU buffer, 2: CPU-only target.
    // Variants 0 and 1 assign the node to the GPU and hand HIP buffers around: HIP-backend libraries only (a CPU-only
    // library never runs GPU-assigned nodes, and OpenCL would need a real OpenCL kernel from the codegen callback).
    for (int variant = CE_OPENVX_HIP ? 0 : 2; variant < 3; variant++) {
        vx_enum id = 0;
        CHECK_OK(vxAllocateUserKernelId(ctx, &id));
        char name[64]; snprintf(name, sizeof(name), "ce.gpu_copy.%d", variant);
        vx_kernel k = vxAddUserKernel(ctx, name, id, gpuCopyKernel, 2, variant == 1 ? validateUserBuffer : validateCopy, nullptr, nullptr);
        CHECK_REF(k);
        vxAddParameterToKernel(k, 0, VX_INPUT, VX_TYPE_IMAGE, VX_PARAMETER_STATE_REQUIRED);
        vxAddParameterToKernel(k, 1, VX_OUTPUT, VX_TYPE_IMAGE, VX_PARAMETER_STATE_REQUIRED);
        amd_kernel_query_target_support_f q = (variant == 2) ? targetCpuOnly : targetCpuGpu;
        vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_QUERY_TARGET_SUPPORT, &q, sizeof(q));
        vx_bool yes = vx_true_e;
        if (variant != 2) vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_GPU_BUFFER_ACCESS_ENABLE, &yes, sizeof(yes));
        amd_kernel_opencl_codegen_callback_f cg = codegen;
        vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_OPENCL_CODEGEN_CALLBACK, &cg, sizeof(cg));
        amd_kernel_opencl_global_work_update_callback_f gw = globalWorkUpdate;
        vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_OPENCL_GLOBAL_WORK_UPDATE_CALLBACK, &gw, sizeof(gw));
        CHECK_OK(vxFinalizeKernel(k));

        // graph: in -> box (GPU) -> virtual -> user kernel -> (virtual) -> not -> out
        vx_graph g = vxCreateGraph(ctx);
        vx_image in = vxCreateImage(ctx, 64, 48, VX_DF_IMAGE_U8), out = vxCreateImage(ctx, 64, 48, VX_DF_IMAGE_U8);
        vx_image v0 = vxCreateVirtualImage(g, 64, 48, VX_DF_IMAGE_U8), v1 = vxCreateVirtualImage(g, 0, 0, VX_DF_IMAGE_VIRT);
        vx_pixel_value_t pv; memset(&pv, 0, sizeof(pv)); pv.U8 = 0x3C;
        vxSetImagePixelValues(in, &pv);
        vxBox3x3Node(g, in, v0);
        vx_node n = vxCreateGenericNode(g, k);
        vxSetParameterByIndex(n, 0, (vx_reference)v0); vxSetParameterByIndex(n, 1, (vx_reference)v1);
        AgoTargetAffinityInfo aff; memset(&aff, 0, sizeof(aff));
        aff.device_type = (variant == 2) ? AGO_TARGET_AFFINITY_CPU : AGO_TARGET_AFFINITY_GPU;
        vxSetNodeAttribute(n, VX_NODE_ATTRIBUTE_AMD_AFFINITY, &aff, sizeof(aff));
        vxNotNode(g, v1, out);
        g_gpu_kernel_calls = g_cpu_kernel_calls = 0;
        vx_status s = vxVerifyGraph(g);
        CHECK(s == VX_SUCCESS, "GPU user kernel variant %d verify -> %d", variant, (int)s);
        if (s == VX_SUCCESS) {
            CHECK_OK(vxProcessGraph(g));
            CHECK_OK(vxProcessGraph(g));
            CHECK(g_gpu_kernel_calls + g_cpu_kernel_calls == 2, "user kernel ran twice (gpu %d, cpu %d)", g_gpu_kernel_calls, g_cpu_kernel_calls);
        }
        vxReleaseNode(&n); vxReleaseImage(&in); vxReleaseImage(&out); vxReleaseImage(&v0); vxReleaseImage(&v1); vxReleaseGraph(&g);
        vxRemoveKernel(k);
    }
    // GPU-buffer-update callback on a virtual single-plane input image
    {
        vx_enum id = 0;
        CHECK_OK(vxAllocateUserKernelId(ctx, &id));
        vx_kernel k = vxAddUserKernel(ctx, "ce.gpu_buffer_update", id, gpuCopyKernel, 2, validateCopy, nullptr, nullptr);
        vxAddParameterToKernel(k, 0, VX_INPUT, VX_TYPE_IMAGE, VX_PARAMETER_STATE_REQUIRED);
        vxAddParameterToKernel(k, 1, VX_OUTPUT, VX_TYPE_IMAGE, VX_PARAMETER_STATE_REQUIRED);
        amd_kernel_query_target_support_f q = targetCpuGpu;
        vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_QUERY_TARGET_SUPPORT, &q, sizeof(q));
        AgoKernelGpuBufferUpdateInfo info = { gpuBufferUpdate, 0 };
        vx_status s = vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_GPU_BUFFER_UPDATE_CALLBACK, &info, sizeof(info));
        CHECK_OK(vxFinalizeKernel(k));
        // HIP-backend libraries with the HIP runtime available to this test only: the callback hands out HIP memory,
        // and an OpenCL GPU node would also need an OpenCL codegen callback (the attribute itself is accepted by HIP
        // and OpenCL builds, which the vxSetKernelAttribute/vxFinalizeKernel calls above cover)
#if CE_HAVE_HIP
        const bool hipStorage = true;
#else
        const bool hipStorage = false;
#endif
        if (s == VX_SUCCESS && CE_OPENVX_HIP && hipStorage) {
            for (int virt = 0; virt < 2; virt++) {
                vx_graph g = vxCreateGraph(ctx);
                vx_image in = vxCreateImage(ctx, 64, 48, VX_DF_IMAGE_U8), out = vxCreateImage(ctx, 64, 48, VX_DF_IMAGE_U8);
                vx_image v0 = virt ? vxCreateVirtualImage(g, 64, 48, VX_DF_IMAGE_U8) : vxCreateImage(ctx, 64, 48, VX_DF_IMAGE_U8);
                vx_image v1 = vxCreateVirtualImage(g, 64, 48, VX_DF_IMAGE_U8);
                vx_pixel_value_t pv; memset(&pv, 0, sizeof(pv)); pv.U8 = 9;
                vxSetImagePixelValues(in, &pv);
                vxBox3x3Node(g, in, v0);
                vx_node n = vxCreateGenericNode(g, k);
                vxSetParameterByIndex(n, 0, (vx_reference)v0); vxSetParameterByIndex(n, 1, (vx_reference)v1);
                vxNotNode(g, v1, out);
                vx_status vs = vxVerifyGraph(g);
                // a non-virtual input is rejected by design ("needs virtual image with single-plane")
                if (virt) {
                    CHECK(vs == VX_SUCCESS, "GPU-buffer-update kernel verify -> %d", (int)vs);
                    if (vs == VX_SUCCESS) CHECK_OK(vxProcessGraph(g));
                }
                else CHECK(vs != VX_SUCCESS, "GPU-buffer-update kernel with a non-virtual input unexpectedly verified");
                vxReleaseNode(&n); vxReleaseImage(&in); vxReleaseImage(&out); vxReleaseImage(&v0); vxReleaseImage(&v1); vxReleaseGraph(&g);
            }
        }
#if CE_HAVE_HIP
        if (g_gpu_update_buffer) { hipFree(g_gpu_update_buffer); g_gpu_update_buffer = nullptr; }
#endif
        vxRemoveKernel(k);
    }
}

} // namespace

void section_user_kernel()
{
    vx_context ctx = ceCreateContext();
    CHECK_REF(ctx);
    testMetaFormats(ctx);
    testKernelAttributes(ctx);
    testRegenCallback(ctx);
    testGpuUserKernel(ctx);
    vxReleaseContext(&ctx);
}
