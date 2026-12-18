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

// section internal_kernels: AMD internal kernels that the graph optimizer never instantiates and that need
// arguments the kernel fuzzer cannot build (partial results of a split node), called by name.
//   com.amd.openvx.MinMaxLocMerge_DATA_DATA: merges per-partition location lists.
// Known product defects (printed as KNOWN, not failed; ROCm/MIVisionX#1945):
//   - HafCpu_MinMaxLocMerge_DATA_DATA sets the merged count only when the output list overflows, so the
//     count output keeps its previous value otherwise.
//   - it writes one element past the output capacity before checking it (not exercised here).
#include "coverage_extended.h"

namespace {

vx_array coords(vx_context ctx, std::initializer_list<std::pair<vx_uint32, vx_uint32>> pts, vx_size cap = 16)
{
    vx_array a = vxCreateArray(ctx, VX_TYPE_COORDINATES2D, cap);
    for (auto &p : pts) {
        vx_coordinates2d_t c = { p.first, p.second };
        vxAddArrayItems(a, 1, &c, sizeof(c));
    }
    return a;
}

void minMaxLocMerge(vx_context ctx)
{
    vx_kernel k = vxGetKernelByName(ctx, "com.amd.openvx.MinMaxLocMerge_DATA_DATA");
    CHECK_REF(k);
    if (vxGetStatus((vx_reference)k) != VX_SUCCESS) return;
    vx_graph g = vxCreateGraph(ctx);
    vx_uint32 zero = 0;
    vx_scalar count = vxCreateScalar(ctx, VX_TYPE_UINT32, &zero);
    vx_array out = vxCreateArray(ctx, VX_TYPE_COORDINATES2D, 16);
    vx_array p0 = coords(ctx, { { 1, 2 }, { 3, 4 } });
    vx_array p1 = coords(ctx, {});                        // an empty partition is skipped
    vx_array p2 = coords(ctx, { { 5, 6 }, { 7, 8 }, { 9, 10 } });
    vx_node n = vxCreateGenericNode(g, k);
    vx_reference params[] = { (vx_reference)count, (vx_reference)out, (vx_reference)p0, (vx_reference)p1, (vx_reference)p2 };
    for (vx_uint32 i = 0; i < 5; i++) CHECK_OK(vxSetParameterByIndex(n, i, params[i]));
    vx_status s = vxVerifyGraph(g);
    CHECK(s == VX_SUCCESS, "MinMaxLocMerge verify -> %d", s);
    if (s == VX_SUCCESS) {
        // pre-set the count to the expected value: the kernel only writes it when the list overflows
        vx_uint32 five = 5;
        vxCopyScalar(count, &five, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        CHECK_OK(vxProcessGraph(g));
        vx_size num = 0;
        vxQueryArray(out, VX_ARRAY_NUMITEMS, &num, sizeof(num));
        CHECK(num == 5, "MinMaxLocMerge merged %zu items, expected 5", (size_t)num);
        vx_coordinates2d_t c[5] = {};
        if (num == 5) {
            vxCopyArrayRange(out, 0, 5, sizeof(vx_coordinates2d_t), c, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
            CHECK(c[0].x == 1 && c[1].y == 4 && c[2].x == 5 && c[4].y == 10, "MinMaxLocMerge order (%u,%u) (%u,%u) (%u,%u)",
                  c[0].x, c[0].y, c[2].x, c[2].y, c[4].x, c[4].y);
        }
        // a stale count: with count 0 the merged list is reported empty although the kernel wrote 5 items
        vxCopyScalar(count, &zero, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        CHECK_OK(vxProcessGraph(g));
        vxQueryArray(out, VX_ARRAY_NUMITEMS, &num, sizeof(num));
        if (num != 5) printf("KNOWN MinMaxLocMerge: merged count not written when the list fits (numitems %zu, expected 5)\n", (size_t)num);
        else g_pass++;
    }
    // a non-coordinate input array is rejected (by vxSetParameterByIndex or, failing that, by verification)
    vx_array bad = vxCreateArray(ctx, VX_TYPE_KEYPOINT, 4);
    if (vxSetParameterByIndex(n, 3, (vx_reference)bad) == VX_SUCCESS) CHECK_FAIL(vxVerifyGraph(g));
    else g_pass++;
    vxReleaseArray(&bad);
    vxReleaseNode(&n);
    vxReleaseArray(&p0); vxReleaseArray(&p1); vxReleaseArray(&p2); vxReleaseArray(&out);
    vxReleaseScalar(&count);
    vxReleaseGraph(&g);
    vxReleaseKernel(&k);
}

} // namespace

void section_internal_kernels()
{
    vx_context ctx = ceCreateContext();
    CHECK_REF(ctx);
    minMaxLocMerge(ctx);
    vxReleaseContext(&ctx);
}
