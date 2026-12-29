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

// Section "api_objects": data-object API paths that conformance does not reach:
//  - thresholds of every data type / image format (vxCreateThreshold, vxCreate[Virtual]ThresholdForImage)
//  - every access/map/copy API on virtual objects (VX_ERROR_OPTIMIZED_AWAY) and on already-mapped objects
//  - scalars with size (FLOAT16, AMD string), tensors from handles/views, image object arrays from tensors
//  - AMD image/array/tensor/context attributes, module internal data, matrix patterns, vxuCopy
//  - HIP memory: images and tensors created from / swapped with device pointers (HIP builds only)
#include "coverage_extended.h"
#include <VX/vx_khr_pipelining.h>
#include <VX/vx_compatibility.h>   // legacy 1.0.1 APIs (vxCreateThreshold, vxAccess*/vxCommit*, vxRead*/vxWrite*)
#if CE_HAVE_HIP
#include <hip/hip_runtime_api.h>
#endif

namespace {

void testThresholds(vx_context ctx)
{
    const vx_enum dtypes[] = { VX_TYPE_BOOL, VX_TYPE_INT8, VX_TYPE_UINT8, VX_TYPE_INT16, VX_TYPE_UINT16, VX_TYPE_INT32, VX_TYPE_UINT32,
                               VX_TYPE_FLOAT32, VX_TYPE_INT64 };
    int created = 0;
    for (vx_enum tt : { VX_THRESHOLD_TYPE_BINARY, VX_THRESHOLD_TYPE_RANGE })
        for (vx_enum dt : dtypes) {
            vx_threshold t = vxCreateThreshold(ctx, tt, dt);
            if (vxGetStatus((vx_reference)t) == VX_SUCCESS) {
                created++;
                vx_enum q = 0;
                CHECK_OK(vxQueryThreshold(t, VX_THRESHOLD_DATA_TYPE, &q, sizeof(q)));
                vx_int32 v = 10, lo = 5, hi = 20;
                if (tt == VX_THRESHOLD_TYPE_BINARY) {
                    vxSetThresholdAttribute(t, VX_THRESHOLD_THRESHOLD_VALUE, &v, sizeof(v));
                    vxQueryThreshold(t, VX_THRESHOLD_THRESHOLD_VALUE, &v, sizeof(v));
                }
                else {
                    vxSetThresholdAttribute(t, VX_THRESHOLD_THRESHOLD_LOWER, &lo, sizeof(lo));
                    vxSetThresholdAttribute(t, VX_THRESHOLD_THRESHOLD_UPPER, &hi, sizeof(hi));
                    vxQueryThreshold(t, VX_THRESHOLD_THRESHOLD_LOWER, &lo, sizeof(lo));
                    vxQueryThreshold(t, VX_THRESHOLD_THRESHOLD_UPPER, &hi, sizeof(hi));
                }
                vx_int32 tv = 1, fv = 0;
                vxSetThresholdAttribute(t, VX_THRESHOLD_TRUE_VALUE, &tv, sizeof(tv));
                vxSetThresholdAttribute(t, VX_THRESHOLD_FALSE_VALUE, &fv, sizeof(fv));
                vxQueryThreshold(t, VX_THRESHOLD_TRUE_VALUE, &tv, sizeof(tv));
                vxQueryThreshold(t, VX_THRESHOLD_FALSE_VALUE, &fv, sizeof(fv));
                CHECK_FAIL(vxQueryThreshold(t, VX_THRESHOLD_TYPE, &q, 1));
                vxReleaseThreshold(&t);
            }
        }
    CHECK(created >= 10, "vxCreateThreshold for %d (type, data type) pairs", created);
    CHECK(vxGetStatus((vx_reference)vxCreateThreshold(ctx, 0x7FFF, VX_TYPE_UINT8)) != VX_SUCCESS, "invalid threshold type rejected");

    const vx_df_image fmts[] = { VX_DF_IMAGE_U1, VX_DF_IMAGE_U8, VX_DF_IMAGE_S16, VX_DF_IMAGE_U16, VX_DF_IMAGE_S32, VX_DF_IMAGE_U32,
                                 VX_DF_IMAGE_RGB, VX_DF_IMAGE_RGBX, VX_DF_IMAGE_NV12, VX_DF_IMAGE_NV21, VX_DF_IMAGE_UYVY, VX_DF_IMAGE_YUYV,
                                 VX_DF_IMAGE_IYUV, VX_DF_IMAGE_YUV4, VX_DF_IMAGE_F32_AMD, VX_DF_IMAGE('B', 'A', 'D', '!') };
    vx_graph g = vxCreateGraph(ctx);
    int real = 0, virt = 0;
    for (vx_enum tt : { VX_THRESHOLD_TYPE_BINARY, VX_THRESHOLD_TYPE_RANGE })
        for (vx_df_image in : fmts)
            for (vx_df_image out : fmts) {
                vx_threshold t = vxCreateThresholdForImage(ctx, tt, in, out);
                if (vxGetStatus((vx_reference)t) == VX_SUCCESS) {
                    real++;
                    vx_pixel_value_t a, b; memset(&a, 0, sizeof(a)); memset(&b, 0, sizeof(b));
                    vxCopyThresholdOutput(t, &a, &b, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
                    vxCopyThresholdOutput(t, &a, &b, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
                    if (tt == VX_THRESHOLD_TYPE_BINARY) {
                        vxCopyThresholdValue(t, &a, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
                        vxCopyThresholdValue(t, &a, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
                        CHECK_FAIL(vxCopyThresholdRange(t, &a, &b, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
                    }
                    else {
                        vxCopyThresholdRange(t, &a, &b, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
                        vxCopyThresholdRange(t, &a, &b, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
                        CHECK_FAIL(vxCopyThresholdValue(t, &a, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
                    }
                    CHECK_FAIL(vxCopyThresholdOutput(t, &a, &b, VX_READ_AND_WRITE, VX_MEMORY_TYPE_HOST));
                    CHECK_FAIL(vxCopyThresholdOutput(t, &a, &b, VX_READ_ONLY, VX_MEMORY_TYPE_NONE));
                    vx_df_image qi = 0, qo = 0;
                    vxQueryThreshold(t, VX_THRESHOLD_INPUT_FORMAT, &qi, sizeof(qi));
                    vxQueryThreshold(t, VX_THRESHOLD_OUTPUT_FORMAT, &qo, sizeof(qo));
                    vxReleaseThreshold(&t);
                }
                vx_threshold v = vxCreateVirtualThresholdForImage(g, tt, in, out);
                if (vxGetStatus((vx_reference)v) == VX_SUCCESS) {
                    virt++;
                    vx_pixel_value_t a, b; memset(&a, 0, sizeof(a)); memset(&b, 0, sizeof(b));
                    // virtual thresholds can't be accessed by the application
                    CHECK(vxCopyThresholdOutput(v, &a, &b, VX_READ_ONLY, VX_MEMORY_TYPE_HOST) != VX_SUCCESS, "virtual threshold output copy");
                    if (tt == VX_THRESHOLD_TYPE_BINARY) vxCopyThresholdValue(v, &a, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
                    else vxCopyThresholdRange(v, &a, &b, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
                    vxReleaseThreshold(&v);
                }
            }
    // vxCreateVirtualThresholdForImage only accepts U8/S16 inputs and U8/U1 outputs (2 x 2 x 2 = 8), so the RGB/RGBX/YUV
    // cases inside it are unreachable
    CHECK(real > 40 && virt == 8, "threshold-for-image combinations: %d real, %d virtual", real, virt);
    vxReleaseGraph(&g);
}

// every access API on virtual objects, and double maps on real objects
void testVirtualAndDoubleMaps(vx_context ctx)
{
    vx_graph g = vxCreateGraph(ctx);
    vx_size dims[2] = { 8, 4 };
    vx_lut vl = vxCreateVirtualLUT(g, VX_TYPE_UINT8, 256);
    vx_distribution vd = vxCreateVirtualDistribution(g, 16, 0, 256);
    vx_array va = vxCreateVirtualArray(g, VX_TYPE_KEYPOINT, 10);
    vx_matrix vm = vxCreateVirtualMatrix(g, VX_TYPE_FLOAT32, 3, 3);
    vx_remap vr = vxCreateVirtualRemap(g, 8, 8, 8, 8);
    vx_tensor vt = vxCreateVirtualTensor(g, 2, dims, VX_TYPE_UINT8, 0);
    vx_image vi = vxCreateVirtualImage(g, 8, 8, VX_DF_IMAGE_U8);
    vx_convolution vc = vxCreateVirtualConvolution(g, 3, 3);
    vx_map_id id; void *ptr = nullptr; vx_size stride = 0;
    vx_uint8 buf[4096];
    CHECK(vxMapLUT(vl, &id, &ptr, VX_READ_ONLY, VX_MEMORY_TYPE_HOST, 0) == VX_ERROR_OPTIMIZED_AWAY, "map virtual LUT");
    ptr = nullptr; CHECK(vxAccessLUT(vl, &ptr, VX_READ_ONLY) == VX_ERROR_OPTIMIZED_AWAY, "access virtual LUT");
    CHECK(vxCopyLUT(vl, buf, VX_READ_ONLY, VX_MEMORY_TYPE_HOST) != VX_SUCCESS, "copy virtual LUT");
    CHECK(vxMapDistribution(vd, &id, &ptr, VX_READ_ONLY, VX_MEMORY_TYPE_HOST, 0) != VX_SUCCESS, "map virtual distribution");
    ptr = nullptr; CHECK(vxAccessDistribution(vd, &ptr, VX_READ_ONLY) != VX_SUCCESS, "access virtual distribution");
    CHECK(vxCopyDistribution(vd, buf, VX_READ_ONLY, VX_MEMORY_TYPE_HOST) != VX_SUCCESS, "copy virtual distribution");
    CHECK(vxMapArrayRange(va, 0, 1, &id, &stride, &ptr, VX_READ_ONLY, VX_MEMORY_TYPE_HOST, 0) != VX_SUCCESS, "map virtual array");
    ptr = nullptr; CHECK(vxAccessArrayRange(va, 0, 1, &stride, &ptr, VX_READ_ONLY) != VX_SUCCESS, "access virtual array");
    CHECK(vxAddArrayItems(va, 1, buf, sizeof(vx_keypoint_t)) != VX_SUCCESS, "add items to virtual array");
    CHECK(vxCopyArrayRange(va, 0, 1, sizeof(vx_keypoint_t), buf, VX_READ_ONLY, VX_MEMORY_TYPE_HOST) != VX_SUCCESS, "copy virtual array");
    vxTruncateArray(va, 0);
    CHECK(vxCopyMatrix(vm, buf, VX_READ_ONLY, VX_MEMORY_TYPE_HOST) != VX_SUCCESS, "copy virtual matrix");
    CHECK(vxReadMatrix(vm, buf) != VX_SUCCESS, "read virtual matrix");
    CHECK(vxWriteMatrix(vm, buf) != VX_SUCCESS, "write virtual matrix");
    vx_rectangle_t r8 = { 0, 0, 8, 8 };
    CHECK(vxMapRemapPatch(vr, &r8, &id, &stride, &ptr, VX_TYPE_COORDINATES2DF, VX_READ_ONLY, VX_MEMORY_TYPE_HOST) != VX_SUCCESS, "map virtual remap");
    CHECK(vxCopyRemapPatch(vr, &r8, 8 * sizeof(vx_coordinates2df_t), buf, VX_TYPE_COORDINATES2DF, VX_READ_ONLY, VX_MEMORY_TYPE_HOST) != VX_SUCCESS, "copy virtual remap");
    vx_size start[2] = { 0, 0 }, end[2] = { 8, 4 }, strides[2] = { 1, 8 };
    CHECK(vxMapTensorPatch(vt, 2, start, end, &id, strides, &ptr, VX_READ_ONLY, VX_MEMORY_TYPE_HOST) != VX_SUCCESS, "map virtual tensor");
    CHECK(vxCopyTensorPatch(vt, 2, start, end, strides, buf, VX_READ_ONLY, VX_MEMORY_TYPE_HOST) != VX_SUCCESS, "copy virtual tensor");
    vx_imagepatch_addressing_t addr = { 0 };
    CHECK(vxMapImagePatch(vi, &r8, 0, &id, &addr, &ptr, VX_READ_ONLY, VX_MEMORY_TYPE_HOST, 0) != VX_SUCCESS, "map virtual image");
    ptr = nullptr; CHECK(vxAccessImagePatch(vi, &r8, 0, &addr, &ptr, VX_READ_ONLY) != VX_SUCCESS, "access virtual image");
    CHECK(vxCommitImagePatch(vi, &r8, 0, &addr, buf) != VX_SUCCESS, "commit virtual image");
    CHECK(vxCopyConvolutionCoefficients(vc, buf, VX_READ_ONLY, VX_MEMORY_TYPE_HOST) != VX_SUCCESS, "copy virtual convolution");
    CHECK(vxReadConvolutionCoefficients(vc, (vx_int16 *)buf) != VX_SUCCESS, "read virtual convolution");
    vx_scalar vs = vxCreateVirtualScalar(g, VX_TYPE_INT32);
    vx_int32 iv = 0;
    CHECK(vxCopyScalar(vs, &iv, VX_READ_ONLY, VX_MEMORY_TYPE_HOST) != VX_SUCCESS, "copy virtual scalar");
    vxReadScalarValue(vs, &iv);
    vxReleaseScalar(&vs);
    vxReleaseLUT(&vl); vxReleaseDistribution(&vd); vxReleaseArray(&va); vxReleaseMatrix(&vm); vxReleaseRemap(&vr);
    vxReleaseTensor(&vt); vxReleaseImage(&vi); vxReleaseConvolution(&vc);
    vxReleaseGraph(&g);

    // map the same object twice: the second map of an identical region is refused
    vx_lut l = vxCreateLUT(ctx, VX_TYPE_UINT8, 256);
    vx_map_id id1, id2; void *p1 = nullptr, *p2 = nullptr;
    CHECK_OK(vxMapLUT(l, &id1, &p1, VX_READ_AND_WRITE, VX_MEMORY_TYPE_HOST, 0));
    CHECK(vxMapLUT(l, &id2, &p2, VX_READ_ONLY, VX_MEMORY_TYPE_HOST, 0) != VX_SUCCESS, "second map of a LUT");
    p2 = nullptr; CHECK(vxAccessLUT(l, &p2, VX_READ_ONLY) != VX_SUCCESS, "access of a mapped LUT");
    CHECK_OK(vxUnmapLUT(l, id1));
    p2 = nullptr; CHECK_OK(vxAccessLUT(l, &p2, VX_READ_AND_WRITE)); CHECK_OK(vxCommitLUT(l, p2));
    vxReleaseLUT(&l);
    vx_distribution d = vxCreateDistribution(ctx, 16, 0, 256);
    CHECK_OK(vxMapDistribution(d, &id1, &p1, VX_READ_ONLY, VX_MEMORY_TYPE_HOST, 0));
    CHECK(vxMapDistribution(d, &id2, &p2, VX_READ_ONLY, VX_MEMORY_TYPE_HOST, 0) != VX_SUCCESS, "second map of a distribution");
    CHECK_OK(vxUnmapDistribution(d, id1));
    p2 = nullptr; CHECK_OK(vxAccessDistribution(d, &p2, VX_READ_AND_WRITE)); CHECK_OK(vxCommitDistribution(d, p2));
    vxReleaseDistribution(&d);
    vx_array a = vxCreateArray(ctx, VX_TYPE_COORDINATES2D, 16);
    vx_coordinates2d_t c[4] = { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 } };
    CHECK_OK(vxAddArrayItems(a, 4, c, sizeof(c[0])));
    CHECK_OK(vxMapArrayRange(a, 0, 4, &id1, &stride, &p1, VX_READ_ONLY, VX_MEMORY_TYPE_HOST, 0));
    CHECK(vxMapArrayRange(a, 0, 4, &id2, &stride, &p2, VX_READ_ONLY, VX_MEMORY_TYPE_HOST, 0) != VX_SUCCESS, "second map of an array range");
    p2 = nullptr; CHECK(vxAccessArrayRange(a, 0, 4, &stride, &p2, VX_READ_ONLY) != VX_SUCCESS, "access of a mapped array range");
    vxAddArrayItems(a, 1, c, sizeof(c[0]));
    CHECK_OK(vxUnmapArrayRange(a, id1));
    CHECK_FAIL(vxAddArrayItems(a, 100, c, sizeof(c[0])));            // over capacity
    vxTruncateArray(a, 4);
    p2 = nullptr; CHECK_OK(vxAccessArrayRange(a, 1, 3, &stride, &p2, VX_READ_AND_WRITE)); CHECK_OK(vxCommitArrayRange(a, 1, 3, p2));
    vx_size n = 0, cap = 0, isz = 0; vx_enum it = 0;
    CHECK_OK(vxQueryArray(a, VX_ARRAY_NUMITEMS, &n, sizeof(n)));
    CHECK_OK(vxQueryArray(a, VX_ARRAY_CAPACITY, &cap, sizeof(cap)));
    CHECK_OK(vxQueryArray(a, VX_ARRAY_ITEMSIZE, &isz, sizeof(isz)));
    CHECK_OK(vxQueryArray(a, VX_ARRAY_ITEMTYPE, &it, sizeof(it)));
    vx_size off = 0; vx_uint8 *hip = nullptr;
    vxQueryArray(a, VX_ARRAY_OFFSET_GPU, &off, sizeof(off));
    vxQueryArray(a, VX_ARRAY_BUFFER_HIP, &hip, sizeof(hip));
    CHECK_FAIL(vxQueryArray(a, VX_ARRAY_ITEMTYPE, &it, 1));
    CHECK_FAIL(vxQueryArray(a, VX_ATTRIBUTE_BASE(VX_ID_KHRONOS, VX_TYPE_ARRAY) + 0x7F, &it, sizeof(it)));
    vxReleaseArray(&a);
    vx_image img = vxCreateImage(ctx, 16, 16, VX_DF_IMAGE_U8);
    vx_rectangle_t r = { 0, 0, 16, 16 };
    CHECK_OK(vxMapImagePatch(img, &r, 0, &id1, &addr, &p1, VX_READ_ONLY, VX_MEMORY_TYPE_HOST, 0));
    CHECK(vxMapImagePatch(img, &r, 0, &id2, &addr, &p2, VX_READ_ONLY, VX_MEMORY_TYPE_HOST, 0) != VX_SUCCESS, "second map of an image patch");
    p2 = nullptr; CHECK(vxAccessImagePatch(img, &r, 0, &addr, &p2, VX_READ_ONLY) != VX_SUCCESS, "access of a mapped image patch");
    CHECK_OK(vxUnmapImagePatch(img, id1));
    // access with a user buffer that has a different stride ("disperse" copies in both directions)
    vx_imagepatch_addressing_t ua = { 16, 16, 2, 40, VX_SCALE_UNITY, VX_SCALE_UNITY, 1, 1 };
    std::vector<vx_uint8> ubuf(40 * 16, 7);
    void *up = ubuf.data();
    CHECK_OK(vxAccessImagePatch(img, &r, 0, &ua, &up, VX_READ_AND_WRITE));
    CHECK_OK(vxCommitImagePatch(img, &r, 0, &ua, up));
    CHECK_OK(vxCommitImagePatch(img, nullptr, 0, &ua, ubuf.data()));   // a NULL rectangle commits nothing
    vxReleaseImage(&img);
    vx_size tdims[2] = { 8, 4 };
    vx_tensor t = vxCreateTensor(ctx, 2, tdims, VX_TYPE_UINT8, 0);
    CHECK_OK(vxMapTensorPatch(t, 2, start, end, &id1, strides, &p1, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
    CHECK(vxMapTensorPatch(t, 2, start, end, &id2, strides, &p2, VX_READ_ONLY, VX_MEMORY_TYPE_HOST) != VX_SUCCESS, "second map of a tensor patch");
    CHECK_OK(vxUnmapTensorPatch(t, id1));
    vx_size bad_end[2] = { 9, 4 }, bad_strides[2] = { 2, 8 };
    CHECK_FAIL(vxMapTensorPatch(t, 2, start, bad_end, &id1, strides, &p1, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
    CHECK_FAIL(vxMapTensorPatch(t, 3, start, end, &id1, strides, &p1, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
    CHECK_FAIL(vxCopyTensorPatch(t, 2, start, end, bad_strides, buf, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
    CHECK_FAIL(vxCopyTensorPatch(t, 2, start, bad_end, strides, buf, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
    vxReleaseTensor(&t);
    vx_remap rm = vxCreateRemap(ctx, 8, 8, 8, 8);
    CHECK_OK(vxMapRemapPatch(rm, &r8, &id1, &stride, &p1, VX_TYPE_COORDINATES2DF, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
    CHECK(vxMapRemapPatch(rm, &r8, &id2, &stride, &p2, VX_TYPE_COORDINATES2DF, VX_READ_ONLY, VX_MEMORY_TYPE_HOST) != VX_SUCCESS, "second map of a remap patch");
    CHECK_OK(vxUnmapRemapPatch(rm, id1));
    vx_rectangle_t rbad = { 0, 0, 9, 8 }, rinv = { 4, 4, 2, 2 };
    CHECK_FAIL(vxMapRemapPatch(rm, &rbad, &id1, &stride, &p1, VX_TYPE_COORDINATES2DF, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
    CHECK_FAIL(vxMapRemapPatch(rm, &rinv, &id1, &stride, &p1, VX_TYPE_COORDINATES2DF, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
    CHECK_FAIL(vxMapRemapPatch(rm, &r8, &id1, &stride, &p1, VX_TYPE_COORDINATES2D, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
    CHECK_FAIL(vxCopyRemapPatch(rm, &rbad, 8 * sizeof(vx_coordinates2df_t), buf, VX_TYPE_COORDINATES2DF, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
    CHECK_FAIL(vxCopyRemapPatch(rm, &rinv, 8 * sizeof(vx_coordinates2df_t), buf, VX_TYPE_COORDINATES2DF, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
    CHECK_FAIL(vxCopyRemapPatch(rm, &r8, 4, buf, VX_TYPE_COORDINATES2DF, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
    CHECK_FAIL(vxCopyRemapPatch(rm, &r8, 8 * sizeof(vx_coordinates2df_t), buf, VX_TYPE_COORDINATES2D, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
    vxReleaseRemap(&rm);
}

void testScalarsAndMatrices(vx_context ctx)
{
    vx_uint16 h = 0x3C00;   // 1.0 in FP16
    vx_scalar s16 = vxCreateScalarWithSize(ctx, VX_TYPE_FLOAT16, &h, sizeof(h));
    CHECK_REF(s16);
    vx_uint16 h2 = 0;
    vx_size isz = 0;
    vxQueryScalar(s16, VX_SCALAR_TYPE, &isz, sizeof(vx_enum));
    vxCopyScalarWithSize(s16, sizeof(h2), &h2, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
    CHECK_FAIL(vxCopyScalarWithSize(s16, 1, &h2, VX_READ_ONLY, VX_MEMORY_TYPE_HOST));
    vxReleaseScalar(&s16);
    const char *text = "coverage_extended string scalar";
    vx_scalar str = vxCreateScalarWithSize(ctx, VX_TYPE_STRING_AMD, text, strlen(text) + 1);
    CHECK_REF(str);
    char back[VX_MAX_STRING_BUFFER_SIZE_AMD] = { 0 };
    vxCopyScalarWithSize(str, sizeof(back), back, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
    vxReleaseScalar(&str);
    vx_scalar str2 = vxCreateScalarWithSize(ctx, VX_TYPE_STRING_AMD, nullptr, 0);
    if (str2) vxReleaseScalar(&str2);
    vx_int32 iv = 5;
    CHECK(vxGetStatus((vx_reference)vxCreateScalarWithSize(ctx, VX_TYPE_INT32, &iv, 2)) != VX_SUCCESS, "scalar with a wrong size");
    vx_scalar sd = vxCreateScalarWithSize(ctx, VX_TYPE_DF_IMAGE, nullptr, sizeof(vx_df_image));
    if (vxGetStatus((vx_reference)sd) == VX_SUCCESS) vxReleaseScalar(&sd);
    // legacy read/write for every scalar type
    const vx_enum types[] = { VX_TYPE_CHAR, VX_TYPE_INT8, VX_TYPE_UINT8, VX_TYPE_INT16, VX_TYPE_UINT16, VX_TYPE_INT32, VX_TYPE_UINT32,
                              VX_TYPE_INT64, VX_TYPE_UINT64, VX_TYPE_FLOAT32, VX_TYPE_FLOAT64, VX_TYPE_ENUM, VX_TYPE_SIZE, VX_TYPE_DF_IMAGE,
                              VX_TYPE_BOOL, VX_TYPE_FLOAT16 };
    for (vx_enum t : types) {
        vx_uint8 v[16] = { 1 };
        vx_scalar s = vxCreateScalar(ctx, t, v);
        if (vxGetStatus((vx_reference)s) != VX_SUCCESS) continue;
        vx_uint8 w[16] = { 0 };
        vxReadScalarValue(s, w);
        vxWriteScalarValue(s, v);
        vx_size sz = 0; vxQueryScalar(s, VX_SCALAR_TYPE, &t, sizeof(t));
        vxQueryReference((vx_reference)s, VX_REFERENCE_COUNT, &sz, sizeof(vx_uint32));
        vxReleaseScalar(&s);
    }
    // matrices from patterns: valid, then the failure releases for bad sizes
    for (vx_enum p : { VX_PATTERN_BOX, VX_PATTERN_CROSS, VX_PATTERN_DISK, VX_PATTERN_OTHER }) {
        vx_matrix m = vxCreateMatrixFromPattern(ctx, p, 5, 5);
        if (vxGetStatus((vx_reference)m) == VX_SUCCESS) vxReleaseMatrix(&m);
        m = vxCreateMatrixFromPatternAndOrigin(ctx, p, 5, 5, 2, 2);
        if (vxGetStatus((vx_reference)m) == VX_SUCCESS) vxReleaseMatrix(&m);
    }
    CHECK(vxGetStatus((vx_reference)vxCreateMatrixFromPattern(ctx, VX_PATTERN_BOX, 0, 5)) != VX_SUCCESS, "pattern with 0 columns");
    CHECK(vxGetStatus((vx_reference)vxCreateMatrixFromPattern(ctx, 0x7FFF, 3, 3)) != VX_SUCCESS, "unknown pattern");
    // KNOWN GAP: the origin is not checked against the matrix size (OpenVX requires origin < size)
    vx_matrix mo = vxCreateMatrixFromPatternAndOrigin(ctx, VX_PATTERN_BOX, 3, 3, 5, 1);
    if (vxGetStatus((vx_reference)mo) == VX_SUCCESS) vxReleaseMatrix(&mo);
    CHECK(vxGetStatus((vx_reference)vxCreateMatrixFromPatternAndOrigin(ctx, 0x7FFF, 3, 3, 1, 1)) != VX_SUCCESS, "unknown pattern with origin");
    vx_matrix m = vxCreateMatrix(ctx, VX_TYPE_FLOAT32, 3, 3);
    vx_float32 mv[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    CHECK_OK(vxWriteMatrix(m, mv)); CHECK_OK(vxReadMatrix(m, mv));
    vx_size ms = 0; vx_coordinates2d_t org; vx_enum pat;
    vxQueryMatrix(m, VX_MATRIX_SIZE, &ms, sizeof(ms)); vxQueryMatrix(m, VX_MATRIX_ORIGIN, &org, sizeof(org));
    vxQueryMatrix(m, VX_MATRIX_PATTERN, &pat, sizeof(pat));
    CHECK_FAIL(vxQueryMatrix(m, VX_MATRIX_ROWS, &ms, 1));
    vxReleaseMatrix(&m);
    vx_convolution cv = vxCreateConvolution(ctx, 3, 3);
    vx_int16 cc[9] = { 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    CHECK_OK(vxWriteConvolutionCoefficients(cv, cc)); CHECK_OK(vxReadConvolutionCoefficients(cv, cc));
    vx_uint32 bad_scale = 3;
    CHECK_FAIL(vxSetConvolutionAttribute(cv, VX_CONVOLUTION_SCALE, &bad_scale, sizeof(bad_scale)));
    CHECK_FAIL(vxQueryConvolution(cv, VX_CONVOLUTION_ROWS, &ms, 1));
    vxReleaseConvolution(&cv);
    vx_lut lut = vxCreateLUT(ctx, VX_TYPE_INT16, 65536);
    vx_uint32 off = 0; vx_size cnt = 0;
    CHECK_OK(vxQueryLUT(lut, VX_LUT_OFFSET, &off, sizeof(off)));
    CHECK_OK(vxQueryLUT(lut, VX_LUT_COUNT, &cnt, sizeof(cnt)));
    CHECK_FAIL(vxQueryLUT(lut, VX_LUT_COUNT, &cnt, 1));
    vxReleaseLUT(&lut);
    vx_distribution dist = vxCreateDistribution(ctx, 10, 3, 100);
    vx_uint32 win = 0; vx_size dsz = 0;
    CHECK_OK(vxQueryDistribution(dist, VX_DISTRIBUTION_WINDOW, &win, sizeof(win)));
    CHECK_OK(vxQueryDistribution(dist, VX_DISTRIBUTION_SIZE, &dsz, sizeof(dsz)));
    CHECK_FAIL(vxQueryDistribution(dist, VX_DISTRIBUTION_BINS, &dsz, 1));
    vxReleaseDistribution(&dist);
}

void testTensors(vx_context ctx)
{
    vx_size dims3[3] = { 16, 8, 3 }, dims2[2] = { 16, 8 };
    // tensor from a host handle: valid, then wrong strides
    std::vector<vx_uint8> host(16 * 8 * 3, 1);
    vx_size st[3] = { 1, 16, 128 }, bad[3] = { 1, 8, 128 };
    vx_tensor th = vxCreateTensorFromHandle(ctx, 3, dims3, VX_TYPE_UINT8, 0, st, host.data(), VX_MEMORY_TYPE_HOST);
    CHECK_REF(th);
    CHECK(vxGetStatus((vx_reference)vxCreateTensorFromHandle(ctx, 3, dims3, VX_TYPE_UINT8, 0, bad, host.data(), VX_MEMORY_TYPE_HOST)) != VX_SUCCESS,
          "tensor from handle with wrong strides");
    CHECK(vxGetStatus((vx_reference)vxCreateTensorFromHandle(ctx, 3, dims3, VX_TYPE_UINT8, 0, st, host.data(), 0x7FFF)) != VX_SUCCESS,
          "tensor from handle with an unknown memory type");
    // queries, including the AMD GPU attributes
    vx_size nd = 0, d[3], o = 0, s[3]; vx_enum dt; vx_int8 fp; void *hp = nullptr; vx_enum mt = 0;
    CHECK_OK(vxQueryTensor(th, VX_TENSOR_NUMBER_OF_DIMS, &nd, sizeof(nd)));
    CHECK_OK(vxQueryTensor(th, VX_TENSOR_DIMS, d, sizeof(d)));
    CHECK_OK(vxQueryTensor(th, VX_TENSOR_DATA_TYPE, &dt, sizeof(dt)));
    CHECK_OK(vxQueryTensor(th, VX_TENSOR_FIXED_POINT_POSITION, &fp, sizeof(fp)));
    vxQueryTensor(th, VX_TENSOR_OFFSET_GPU, &o, sizeof(o));
    vxQueryTensor(th, VX_TENSOR_STRIDE_GPU, s, sizeof(s));
    vxQueryTensor(th, VX_TENSOR_BUFFER_HIP, &hp, sizeof(hp));
    vxQueryTensor(th, VX_TENSOR_MEMORY_TYPE, &mt, sizeof(mt));
    vxQueryTensor(th, VX_TENSOR_STRIDE_GPU, s, 1);
    CHECK_FAIL(vxQueryTensor(th, VX_TENSOR_DIMS, d, 1));
    CHECK_FAIL(vxQueryTensor(th, VX_ATTRIBUTE_BASE(VX_ID_KHRONOS, VX_TYPE_TENSOR) + 0x7F, &nd, sizeof(nd)));
    // swap the host handle
    std::vector<vx_uint8> host2(host.size(), 2);
    void *prev = nullptr;
    CHECK_OK(vxSwapTensorHandle(th, host2.data(), &prev));
    CHECK(prev == host.data(), "swap tensor handle returns the previous pointer");
    CHECK_OK(vxSwapTensorHandle(th, nullptr, &prev));
    // image object arrays from tensors: valid, then each error path
    vx_tensor t3 = vxCreateTensor(ctx, 3, dims3, VX_TYPE_UINT8, 0);
    vx_rectangle_t rect = { 0, 0, 16, 8 };
    vx_object_array oa = vxCreateImageObjectArrayFromTensor(t3, &rect, 3, 1, VX_DF_IMAGE_U8);
    CHECK_REF(oa);
    if (vxGetStatus((vx_reference)oa) == VX_SUCCESS) vxReleaseObjectArray(&oa);
    vx_tensor t2 = vxCreateTensor(ctx, 2, dims2, VX_TYPE_UINT8, 0);
    CHECK(vxGetStatus((vx_reference)vxCreateImageObjectArrayFromTensor(t2, &rect, 3, 1, VX_DF_IMAGE_U8)) != VX_SUCCESS, "objarr from 2-D tensor");
    CHECK(vxGetStatus((vx_reference)vxCreateImageObjectArrayFromTensor(t3, &rect, 3, 1, VX_DF_IMAGE_RGB)) != VX_SUCCESS, "objarr with RGB format");
    CHECK(vxGetStatus((vx_reference)vxCreateImageObjectArrayFromTensor(t3, &rect, 4, 1, VX_DF_IMAGE_U8)) != VX_SUCCESS, "objarr with too many items");
    vx_rectangle_t big = { 0, 0, 32, 8 };
    CHECK(vxGetStatus((vx_reference)vxCreateImageObjectArrayFromTensor(t3, &big, 3, 1, VX_DF_IMAGE_U8)) != VX_SUCCESS, "objarr rectangle outside");
    vx_size dimsS16[3] = { 16, 8, 2 };
    vx_tensor ts = vxCreateTensor(ctx, 3, dimsS16, VX_TYPE_INT16, 8);
    vx_object_array oas = vxCreateImageObjectArrayFromTensor(ts, &rect, 2, 1, VX_DF_IMAGE_S16);
    if (vxGetStatus((vx_reference)oas) == VX_SUCCESS) vxReleaseObjectArray(&oas);
    // tensor views: valid, wrong number of dims, and a view of a virtual tensor
    vx_size vs[2] = { 2, 2 }, ve[2] = { 10, 6 };
    vx_tensor view = vxCreateTensorFromView(t2, 2, vs, ve);
    CHECK_REF(view);
    if (vxGetStatus((vx_reference)view) == VX_SUCCESS) vxReleaseTensor(&view);
    CHECK(vxGetStatus((vx_reference)vxCreateTensorFromView(t2, 3, vs, ve)) != VX_SUCCESS, "tensor view with wrong ndims");
    vx_graph g = vxCreateGraph(ctx);
    vx_tensor vt = vxCreateVirtualTensor(g, 2, dims2, VX_TYPE_UINT8, 0);
    vx_tensor vview = vxCreateTensorFromView(vt, 2, vs, ve);
    if (vxGetStatus((vx_reference)vview) == VX_SUCCESS) vxReleaseTensor(&vview);
    vxReleaseTensor(&vt);
    vxReleaseGraph(&g);
    vxReleaseTensor(&ts); vxReleaseTensor(&t2); vxReleaseTensor(&t3); vxReleaseTensor(&th);
}

void testImagesAndContext(vx_context ctx)
{
    // pixel values for every format, and a U1 ROI with an unaligned start
    const vx_df_image fmts[] = { VX_DF_IMAGE_U1, VX_DF_IMAGE_U8, VX_DF_IMAGE_S16, VX_DF_IMAGE_U16, VX_DF_IMAGE_S32, VX_DF_IMAGE_U32,
                                 VX_DF_IMAGE_RGB, VX_DF_IMAGE_RGBX, VX_DF_IMAGE_NV12, VX_DF_IMAGE_NV21, VX_DF_IMAGE_UYVY, VX_DF_IMAGE_YUYV,
                                 VX_DF_IMAGE_IYUV, VX_DF_IMAGE_YUV4 };
    vx_pixel_value_t pv; memset(&pv, 0, sizeof(pv)); pv.U1 = vx_true_e;
    for (vx_df_image f : fmts) {
        vx_image img = vxCreateImage(ctx, 32, 16, f);
        CHECK_OK(vxSetImagePixelValues(img, &pv));
        vx_rectangle_t r = { (vx_uint32)(f == VX_DF_IMAGE_U1 ? 8 : 3), 2, 29, 14 };   // U1 ROIs start on a byte
        if (f == VX_DF_IMAGE_U1 || f == VX_DF_IMAGE_U8) {
            vx_image roi = vxCreateImageFromROI(img, &r);
            CHECK_OK(vxSetImagePixelValues(roi, &pv));
            vxReleaseImage(&roi);
        }
        // AMD attributes
        void *hip = nullptr; vx_uint32 off = 0, stride = 0; vx_bool user = vx_false_e; void *host = nullptr;
        vxQueryImage(img, VX_IMAGE_ATTRIBUTE_AMD_HIP_BUFFER, &hip, sizeof(hip));
        vxQueryImage(img, VX_IMAGE_ATTRIBUTE_AMD_GPU_BUFFER_OFFSET, &off, sizeof(off));
        vxQueryImage(img, VX_IMAGE_ATTRIBUTE_AMD_GPU_BUFFER_STRIDE, &stride, sizeof(stride));
        vxQueryImage(img, VX_IMAGE_ATTRIBUTE_AMD_ENABLE_USER_BUFFER_GPU, &user, sizeof(user));
        vxQueryImage(img, VX_IMAGE_ATTRIBUTE_AMD_HOST_BUFFER, &host, sizeof(host));
        vx_size planes = 0, size = 0; vx_enum space = 0, range = 0, mem = 0;
        vxQueryImage(img, VX_IMAGE_PLANES, &planes, sizeof(planes));
        vxQueryImage(img, VX_IMAGE_SIZE, &size, sizeof(size));
        vxQueryImage(img, VX_IMAGE_SPACE, &space, sizeof(space));
        vxQueryImage(img, VX_IMAGE_RANGE, &range, sizeof(range));
        vxQueryImage(img, VX_IMAGE_MEMORY_TYPE, &mem, sizeof(mem));
        // setting the GPU buffer of an image without a user GPU buffer is refused
        CHECK_FAIL(vxSetImageAttribute(img, VX_IMAGE_ATTRIBUTE_AMD_HIP_BUFFER, &hip, sizeof(hip)));
        CHECK_FAIL(vxSetImageAttribute(img, VX_IMAGE_ATTRIBUTE_AMD_GPU_BUFFER_OFFSET, &off, sizeof(off)));
        vxReleaseImage(&img);
    }
    // NOTE: vxSetImagePixelValues(image, NULL) dereferences the NULL pointer (vx_api.cpp), so it is not called here
    CHECK_FAIL(vxSetImagePixelValues(nullptr, &pv));
    // virtual image queries before the graph is verified (not fully configured)
    vx_graph g = vxCreateGraph(ctx);
    vx_image v = vxCreateVirtualImage(g, 0, 0, VX_DF_IMAGE_VIRT);
    vx_image vn = vxCreateVirtualImage(g, 0, 0, VX_DF_IMAGE_NV12);
    vx_size sz = 0; vx_uint32 w = 0;
    vxQueryImage(v, VX_IMAGE_SIZE, &sz, sizeof(sz));
    vxQueryImage(vn, VX_IMAGE_SIZE, &sz, sizeof(sz));
    vxQueryImage(v, VX_IMAGE_WIDTH, &w, sizeof(w));
    vxReleaseImage(&v); vxReleaseImage(&vn);
    vxReleaseGraph(&g);

    // context attributes
    int dev = -1;
    vxQueryContext(ctx, VX_CONTEXT_ATTRIBUTE_AMD_HIP_DEVICE, &dev, sizeof(dev));
    vxQueryContext(ctx, VX_CONTEXT_ATTRIBUTE_AMD_HIP_DEVICE, &dev, 0);
    CHECK_FAIL(vxQueryContext(ctx, VX_ATTRIBUTE_BASE(VX_ID_KHRONOS, VX_TYPE_CONTEXT) + 0x7F, &dev, sizeof(dev)));
    CHECK_FAIL(vxQueryContext(ctx, VX_CONTEXT_VENDOR_ID, &dev, 1));
    vx_context c2 = ceCreateContext();
    int d0 = 0, dneg = -1;
    vxSetContextAttribute(c2, VX_CONTEXT_ATTRIBUTE_AMD_HIP_DEVICE, &dneg, sizeof(dneg));   // invalid device
    vxSetContextAttribute(c2, VX_CONTEXT_ATTRIBUTE_AMD_HIP_DEVICE, &d0, sizeof(d0));
    vxSetContextAttribute(c2, VX_CONTEXT_ATTRIBUTE_AMD_HIP_DEVICE, &d0, sizeof(d0));       // already created
    vx_enum policy = VX_BORDER_POLICY_DEFAULT_TO_UNDEFINED;
    vxSetContextAttribute(c2, VX_CONTEXT_IMMEDIATE_BORDER_POLICY, &policy, sizeof(policy));
    policy = 0x7FFF;
    CHECK_FAIL(vxSetContextAttribute(c2, VX_CONTEXT_IMMEDIATE_BORDER_POLICY, &policy, sizeof(policy)));
    vx_border_t border = { VX_BORDER_REPLICATE, { { 0 } } };
    CHECK_OK(vxSetContextAttribute(c2, VX_CONTEXT_IMMEDIATE_BORDER, &border, sizeof(border)));
    border.mode = 0x7FFF;
    CHECK_FAIL(vxSetContextAttribute(c2, VX_CONTEXT_IMMEDIATE_BORDER, &border, sizeof(border)));
    CHECK_FAIL(vxSetContextAttribute(c2, VX_ATTRIBUTE_BASE(VX_ID_KHRONOS, VX_TYPE_CONTEXT) + 0x7F, &d0, sizeof(d0)));
    // module internal data
    int blob = 42; void *bp = nullptr; vx_size bs = 0;
    // module data is kept per loaded module, so it needs a module (vx_rpp, if it is installed)
    CHECK_FAIL(vxSetModuleInternalData(c2, "no_such_module", &blob, sizeof(blob)));
    CHECK_FAIL(vxGetModuleInternalData(c2, "no_such_module", &bp, &bs));
    CHECK_FAIL(vxGetModuleInternalData(c2, nullptr, &bp, &bs));
    if (vxLoadKernels(c2, "vx_rpp") == VX_SUCCESS) {
        CHECK_OK(vxSetModuleInternalData(c2, "vx_rpp", &blob, sizeof(blob)));
        CHECK_OK(vxGetModuleInternalData(c2, "vx_rpp", &bp, &bs));
        CHECK(bp == &blob && bs == sizeof(blob), "module internal data round trip");
        vxSetModuleInternalData(c2, "vx_rpp", nullptr, 0);
        vxUnloadKernels(c2, "vx_rpp");
    }
    vxReleaseContext(&c2);

    // vxuCopy for several object types, and vxCopyNode through a graph
    vx_image a = vxCreateImage(ctx, 16, 16, VX_DF_IMAGE_U8), b = vxCreateImage(ctx, 16, 16, VX_DF_IMAGE_U8);
    vxSetImagePixelValues(a, &pv);
    CHECK_OK(vxuCopy(ctx, (vx_reference)a, (vx_reference)b));
    vx_array aa = vxCreateArray(ctx, VX_TYPE_UINT32, 8), ab = vxCreateArray(ctx, VX_TYPE_UINT32, 8);
    vx_uint32 items[3] = { 1, 2, 3 };
    vxAddArrayItems(aa, 3, items, sizeof(vx_uint32));
    vxuCopy(ctx, (vx_reference)aa, (vx_reference)ab);
    vx_int32 x1 = 4, x2 = 0;
    vx_scalar s1 = vxCreateScalar(ctx, VX_TYPE_INT32, &x1), s2 = vxCreateScalar(ctx, VX_TYPE_INT32, &x2);
    vxuCopy(ctx, (vx_reference)s1, (vx_reference)s2);
    CHECK_FAIL(vxuCopy(ctx, (vx_reference)a, (vx_reference)s2));   // type mismatch
    vxReleaseImage(&a); vxReleaseImage(&b); vxReleaseArray(&aa); vxReleaseArray(&ab); vxReleaseScalar(&s1); vxReleaseScalar(&s2);
}

void testGraphAttributesAndReplicate(vx_context ctx)
{
    vx_graph g = vxCreateGraph(ctx);
    vx_uint32 depth = 3;
    vxSetGraphAttribute(g, VX_GRAPH_PIPELINE_DEPTH, &depth, sizeof(depth));
    CHECK_FAIL(vxSetGraphAttribute(g, VX_GRAPH_PIPELINE_DEPTH, &depth, 1));
    vx_uint32 threads = 2;
    vxSetGraphAttribute(g, VX_GRAPH_ATTRIBUTE_AMD_CPU_NUM_THREADS, &threads, sizeof(threads));
    CHECK_FAIL(vxSetGraphAttribute(g, VX_ATTRIBUTE_BASE(VX_ID_KHRONOS, VX_TYPE_GRAPH) + 0x7F, &depth, sizeof(depth)));
    // replicate: an object-array node with incompatible replicate flags
    vx_image ex = vxCreateImage(ctx, 16, 16, VX_DF_IMAGE_U8);
    vx_object_array in = vxCreateObjectArray(ctx, (vx_reference)ex, 3), out = vxCreateObjectArray(ctx, (vx_reference)ex, 3);
    vx_object_array out2 = vxCreateObjectArray(ctx, (vx_reference)ex, 2);
    vx_image i0 = (vx_image)vxGetObjectArrayItem(in, 0), o0 = (vx_image)vxGetObjectArrayItem(out, 0), o20 = (vx_image)vxGetObjectArrayItem(out2, 0);
    vx_node n = vxNotNode(g, i0, o0);
    vx_bool both[2] = { vx_true_e, vx_true_e }, none[2] = { vx_false_e, vx_false_e };
    CHECK_OK(vxReplicateNode(g, n, both, 2));
    CHECK_FAIL(vxReplicateNode(g, n, none, 3));                         // wrong parameter count
    vx_graph g2 = vxCreateGraph(ctx);
    vx_node n2 = vxNotNode(g2, i0, o20);                                // object arrays of different sizes
    CHECK_FAIL(vxReplicateNode(g2, n2, both, 2));
    vx_image plain = vxCreateImage(ctx, 16, 16, VX_DF_IMAGE_U8);
    vx_node n3 = vxNotNode(g2, plain, o0);                              // input not in an object array
    CHECK_FAIL(vxReplicateNode(g2, n3, both, 2));
    vxReleaseNode(&n3); vxReleaseNode(&n2); vxReleaseNode(&n);
    vxReleaseImage(&plain); vxReleaseImage(&i0); vxReleaseImage(&o0); vxReleaseImage(&o20); vxReleaseImage(&ex);
    vxReleaseObjectArray(&in); vxReleaseObjectArray(&out); vxReleaseObjectArray(&out2);
    vxReleaseGraph(&g2); vxReleaseGraph(&g);
}

#if CE_HAVE_HIP
// images and tensors on device memory owned by the application
void testHipHandles(vx_context ctx)
{
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) { printf("  note: no HIP device, skipping HIP handle tests\n"); return; }
    const vx_uint32 W = 64, H = 48;
    void *d0 = nullptr, *d1 = nullptr, *d2 = nullptr, *d3 = nullptr;
    CHECK(hipMalloc(&d0, W * H) == hipSuccess && hipMalloc(&d1, W * H) == hipSuccess &&
          hipMalloc(&d2, W * H / 2) == hipSuccess && hipMalloc(&d3, W * H) == hipSuccess, "hipMalloc");
    hipMemset(d0, 0x10, W * H); hipMemset(d1, 0x20, W * H); hipMemset(d2, 0x80, W * H / 2); hipMemset(d3, 0x30, W * H);
    // single-plane U8 image on device memory
    vx_imagepatch_addressing_t addr = { W, H, 1, (vx_int32)W, VX_SCALE_UNITY, VX_SCALE_UNITY, 1, 1 };
    void *ptrs[1] = { d0 };
    vx_image img = vxCreateImageFromHandle(ctx, VX_DF_IMAGE_U8, &addr, ptrs, VX_MEMORY_TYPE_HIP);
    CHECK_REF(img);
    // NV12 image on device memory (two planes)
    vx_imagepatch_addressing_t addr2[2] = { { W, H, 1, (vx_int32)W, VX_SCALE_UNITY, VX_SCALE_UNITY, 1, 1 },
                                            { W, H, 2, (vx_int32)W, VX_SCALE_UNITY, VX_SCALE_UNITY, 2, 2 } };
    void *nv[2] = { d3, d2 };
    vx_image nv12 = vxCreateImageFromHandle(ctx, VX_DF_IMAGE_NV12, addr2, nv, VX_MEMORY_TYPE_HIP);
    CHECK_REF(nv12);
    // an ROI of the device image follows swaps
    vx_rectangle_t r = { 8, 8, 40, 40 };
    vx_image roi = vxCreateImageFromROI(img, &r);
    CHECK_REF(roi);
    vx_enum mt = 0; void *hp = nullptr;
    CHECK_OK(vxQueryImage(img, VX_IMAGE_MEMORY_TYPE, &mt, sizeof(mt)));
    CHECK(mt == VX_MEMORY_TYPE_HIP, "memory type of a HIP image %d", mt);
    CHECK_OK(vxQueryImage(img, VX_IMAGE_ATTRIBUTE_AMD_HIP_BUFFER, &hp, sizeof(hp)));
    CHECK(hp == d0, "HIP buffer of a HIP image");
    // use it in a GPU graph: img -> not -> out, roi -> box -> out2, nv12 -> channel extract Y
    vx_graph g = vxCreateGraph(ctx);
    AgoTargetAffinityInfo aff; memset(&aff, 0, sizeof(aff)); aff.device_type = AGO_TARGET_AFFINITY_GPU;
    vxSetGraphAttribute(g, VX_GRAPH_ATTRIBUTE_AMD_AFFINITY, &aff, sizeof(aff));
    vx_image out = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8), out2 = vxCreateImage(ctx, 32, 32, VX_DF_IMAGE_U8), y = vxCreateImage(ctx, W, H, VX_DF_IMAGE_U8);
    vxNotNode(g, img, out);
    vxBox3x3Node(g, roi, out2);
    vxChannelExtractNode(g, nv12, VX_CHANNEL_Y, y);
    vx_status s = vxVerifyGraph(g);
    CHECK(s == VX_SUCCESS, "graph on HIP handles verify -> %d", (int)s);
    if (s == VX_SUCCESS) {
        CHECK_OK(vxProcessGraph(g));
        vx_uint8 v = 0; vx_rectangle_t p = { 1, 1, 2, 2 }; vx_imagepatch_addressing_t a1 = { 1, 1, 1, 1 };
        vxCopyImagePatch(out, &p, 0, &a1, &v, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
        CHECK(v == 0xEF, "NOT of a HIP image: 0x%02x", v);
        // swap the device buffers (single plane, then multi-plane) and run again
        void *prev[2] = { nullptr, nullptr };
        void *np[1] = { d1 };
        CHECK_OK(vxSwapImageHandle(img, np, prev, 1));
        CHECK(prev[0] == d0, "swap returns the previous device pointer");
        void *nv2[2] = { d0, d2 };
        CHECK_OK(vxSwapImageHandle(nv12, nv2, prev, 2));
        CHECK_OK(vxProcessGraph(g));
        vxCopyImagePatch(out, &p, 0, &a1, &v, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
        CHECK(v == 0xDF, "NOT after swapping the device buffer: 0x%02x", v);
        CHECK_OK(vxSwapImageHandle(img, nullptr, prev, 1));          // reclaim: no buffer
        CHECK_OK(vxSwapImageHandle(nv12, nullptr, prev, 2));
    }
    vxReleaseGraph(&g);
    vxReleaseImage(&out); vxReleaseImage(&out2); vxReleaseImage(&y); vxReleaseImage(&roi); vxReleaseImage(&img); vxReleaseImage(&nv12);
    // tensor on device memory
    vx_size dims[2] = { W, H }, st[2] = { 1, W };
    vx_tensor t = vxCreateTensorFromHandle(ctx, 2, dims, VX_TYPE_UINT8, 0, st, d3, VX_MEMORY_TYPE_HIP);
    CHECK_REF(t);
    if (vxGetStatus((vx_reference)t) == VX_SUCCESS) {
        void *tp = nullptr, *prev = nullptr; vx_enum tm = 0;
        vxQueryTensor(t, VX_TENSOR_BUFFER_HIP, &tp, sizeof(tp));
        vxQueryTensor(t, VX_TENSOR_MEMORY_TYPE, &tm, sizeof(tm));
        CHECK(tp == d3, "HIP buffer of a HIP tensor");
        CHECK_OK(vxSwapTensorHandle(t, d1, &prev));
        CHECK(prev == d3, "swap tensor returns the previous device pointer");
        vx_size start[2] = { 0, 0 }, end[2] = { W, H };
        std::vector<vx_uint8> hostbuf(W * H);
        vxCopyTensorPatch(t, 2, start, end, st, hostbuf.data(), VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
        vx_rectangle_t rr = { 0, 0, W, H / 3 };
        vx_object_array oa = vxCreateImageObjectArrayFromTensor(t, &rr, 1, 1, VX_DF_IMAGE_U8);   // device tensors are not supported
        if (vxGetStatus((vx_reference)oa) == VX_SUCCESS) vxReleaseObjectArray(&oa);
        CHECK_OK(vxSwapTensorHandle(t, nullptr, &prev));
        vxReleaseTensor(&t);
    }
    hipFree(d0); hipFree(d1); hipFree(d2); hipFree(d3);
}
#endif

} // namespace

void section_api_objects()
{
    vx_context ctx = ceCreateContext();
    CHECK_REF(ctx);
    testThresholds(ctx);
    testVirtualAndDoubleMaps(ctx);
    testScalarsAndMatrices(ctx);
    testTensors(ctx);
    testImagesAndContext(ctx);
    testGraphAttributesAndReplicate(ctx);
#if CE_HAVE_HIP
    testHipHandles(ctx);
#else
    printf("  note: built without HIP headers, HIP handle tests skipped\n");
#endif
    vxReleaseContext(&ctx);
}
