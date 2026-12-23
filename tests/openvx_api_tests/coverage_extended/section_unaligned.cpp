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

// section unaligned: every vision function on images whose planes are NOT 16-byte aligned.
// The CPU kernels pick a fast path when all their buffers share one alignment and fall back to
// prefix/postfix and unaligned-load code otherwise; images allocated by the library are always
// aligned, so only user-memory images (vxCreateImageFromHandle) reach the fallbacks.
// Each case is run four times in one child process:
//   variant 0: images from vxCreateImage (aligned),
//   variant 1: host-handle images, tight strides, a different byte offset for every image and plane,
//   variant 2: host-handle images, aligned start, padded odd strides,
//   variant 3: host-handle images, other offsets and padded strides.
// All outputs (images, scalars, arrays, distributions) must be bit-identical to variant 0.
// A child that crashes or hangs is reported as a failure (with the case name) and the next case runs.
#include "coverage_extended.h"
#include <VX/vx_compatibility.h>
#include <functional>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

vx_uint32 W = 70, H = 12;           // current geometry (set per pass); widths even for the chroma-subsampled formats
const int kVariants = 4;
const vx_uint32 kNoCompare = 0xFFFFFFFF;   // image "margin" of an output that is run but not compared

struct PlaneDesc { vx_uint32 w, h, bpp; };

std::vector<PlaneDesc> planesOf(vx_df_image f, vx_uint32 w, vx_uint32 h)
{
    switch (f) {
    case VX_DF_IMAGE_U8: return { { w, h, 1 } };
    case VX_DF_IMAGE_U16: case VX_DF_IMAGE_S16: return { { w, h, 2 } };
    case VX_DF_IMAGE_U32: case VX_DF_IMAGE_S32: return { { w, h, 4 } };
    case VX_DF_IMAGE_RGB: return { { w, h, 3 } };
    case VX_DF_IMAGE_RGBX: return { { w, h, 4 } };
    case VX_DF_IMAGE_UYVY: case VX_DF_IMAGE_YUYV: return { { w, h, 2 } };
    case VX_DF_IMAGE_NV12: case VX_DF_IMAGE_NV21: return { { w, h, 1 }, { w / 2, h / 2, 2 } };
    case VX_DF_IMAGE_IYUV: return { { w, h, 1 }, { w / 2, h / 2, 1 }, { w / 2, h / 2, 1 } };
    case VX_DF_IMAGE_YUV4: return { { w, h, 1 }, { w, h, 1 }, { w, h, 1 } };
    default: return {};
    }
}

// bytes of one mapped row; packed formats (U1) have stride_x == 0 and give their pixel distance in stride_x_bits
size_t patchRowBits(const vx_imagepatch_addressing_t &a)
{
    size_t n = a.dim_x / a.step_x;
    return a.stride_x ? n * (size_t)a.stride_x * 8 : n * a.stride_x_bits;
}
size_t patchRowBytes(const vx_imagepatch_addressing_t &a) { return (patchRowBits(a) + 7) / 8; }

// the graph of one case and the objects it owns
struct Env {
    vx_context ctx = nullptr;
    vx_graph g = nullptr;
    const char *name = "";                           // case name (for messages)
    int variant = 0;
    int count = 0;                                   // objects created so far (varies the offsets)
    std::vector<std::vector<vx_uint8>> mem;          // host memory of the handle images
    std::vector<vx_reference> refs;                  // released at the end
    std::vector<std::pair<vx_reference, vx_uint32>> outs;   // compared outputs (image margin)

    vx_reference keep(vx_reference r) { refs.push_back(r); return r; }

    vx_image make(vx_df_image f, vx_uint32 w, vx_uint32 h)
    {
        int idx = count++;
        if (variant == 0) return (vx_image)keep((vx_reference)vxCreateImage(ctx, w, h, f));
        std::vector<PlaneDesc> pl = planesOf(f, w, h);
        if (pl.empty()) return (vx_image)keep((vx_reference)vxCreateImage(ctx, w, h, f));
        vx_imagepatch_addressing_t addr[4] = {};
        void *ptrs[4] = {};
        // elements stay naturally aligned (offsets and padding are multiples of the element size)
        vx_uint32 elem = (f == VX_DF_IMAGE_U16 || f == VX_DF_IMAGE_S16) ? 2 : (f == VX_DF_IMAGE_U32 || f == VX_DF_IMAGE_S32) ? 4 : 1;
        for (size_t p = 0; p < pl.size(); p++) {
            vx_uint32 row = pl[p].w * pl[p].bpp;
            vx_uint32 offset = 0, pad = 0;
            if (variant == 1) offset = (idx * 5 + (int)p * 3 + 1) & 15;
            if (variant == 2) pad = 1 + (idx * 3 + (int)p * 5) % 13;
            if (variant == 3) { offset = (idx * 7 + (int)p * 11 + 8) & 15; pad = 2 + (idx + (int)p * 7) % 11; }
            offset = offset / elem * elem;
            pad = (pad + elem - 1) / elem * elem;
            vx_uint32 stride = row + pad;
            mem.emplace_back((size_t)stride * pl[p].h + 128, 0);
            vx_uint8 *base = mem.back().data();
            base = (vx_uint8 *)(((uintptr_t)base + 15) & ~(uintptr_t)15) + offset;
            ptrs[p] = base;
            addr[p].dim_x = w; addr[p].dim_y = h;
            addr[p].stride_x = (vx_int32)pl[p].bpp; addr[p].stride_y = (vx_int32)stride;
            addr[p].scale_x = VX_SCALE_UNITY; addr[p].scale_y = VX_SCALE_UNITY;
            addr[p].step_x = 1; addr[p].step_y = 1;
        }
        return (vx_image)keep((vx_reference)vxCreateImageFromHandle(ctx, f, addr, ptrs, VX_MEMORY_TYPE_HOST));
    }

    // write a pattern (or a constant) into every plane
    void fill(vx_image img, int seed, int constant = -1)
    {
        vx_uint32 w = 0, h = 0; vx_size planes = 0;
        vxQueryImage(img, VX_IMAGE_WIDTH, &w, sizeof(w));
        vxQueryImage(img, VX_IMAGE_HEIGHT, &h, sizeof(h));
        vxQueryImage(img, VX_IMAGE_PLANES, &planes, sizeof(planes));
        for (vx_uint32 p = 0; p < planes; p++) {
            vx_rectangle_t r = { 0, 0, w, h };
            vx_map_id id; vx_imagepatch_addressing_t a; void *ptr = nullptr;
            if (vxMapImagePatch(img, &r, p, &id, &a, &ptr, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST, VX_NOGAP_X) != VX_SUCCESS) continue;
            for (vx_uint32 y = 0; y < a.dim_y / a.step_y; y++) {
                vx_uint8 *row = (vx_uint8 *)ptr + (size_t)y * a.stride_y;
                size_t n = patchRowBytes(a);
                for (vx_uint32 x = 0; x < n; x++)
                    row[x] = constant >= 0 ? (vx_uint8)constant
                                           : (vx_uint8)((x * 7 + y * 13 + seed * 29 + p * 51 + ((x * y) >> 3) + ((x * x) >> 4)) & 0xFF);
            }
            vxUnmapImagePatch(img, id);
        }
    }
    vx_image in(vx_df_image f, vx_uint32 w = W, vx_uint32 h = H) { vx_image i = make(f, w, h); fill(i, count); return i; }
    vx_image out(vx_df_image f, vx_uint32 w = W, vx_uint32 h = H, vx_uint32 margin = 0)
    {
        vx_image i = make(f, w, h);
        fill(i, 0, 0x5A);                         // same initial content in every variant
        outs.push_back({ (vx_reference)i, margin });
        return i;
    }
    vx_image inout(vx_df_image f) { vx_image i = make(f, W, H); fill(i, count); outs.push_back({ (vx_reference)i, 0 }); return i; }
    vx_image virt(vx_df_image f, vx_uint32 w = W, vx_uint32 h = H) { return (vx_image)keep((vx_reference)vxCreateVirtualImage(g, w, h, f)); }
    template <typename T> vx_scalar sc(vx_enum type, T v) { return (vx_scalar)keep((vx_reference)vxCreateScalar(ctx, type, &v)); }
    vx_scalar outScalar(vx_enum type) { vx_uint64 z = 0; vx_scalar s = (vx_scalar)keep((vx_reference)vxCreateScalar(ctx, type, &z)); outs.push_back({ (vx_reference)s, 0 }); return s; }
    vx_array outArray(vx_enum type, vx_size cap) { vx_array a = (vx_array)keep((vx_reference)vxCreateArray(ctx, type, cap)); outs.push_back({ (vx_reference)a, 0 }); return a; }
    vx_distribution outDist(vx_size bins, vx_int32 offset, vx_uint32 range)
    {
        vx_distribution d = (vx_distribution)keep((vx_reference)vxCreateDistribution(ctx, bins, offset, range));
        outs.push_back({ (vx_reference)d, 0 });
        return d;
    }
    void border(vx_node n, vx_enum mode, vx_uint8 value = 0)
    {
        vx_border_t b = {}; b.mode = mode; b.constant_value.U8 = value;
        vxSetNodeAttribute(n, VX_NODE_BORDER, &b, sizeof(b));
    }
    vx_node node(vx_node n) { keep((vx_reference)n); return n; }
};

// serialized outputs of one variant
void appendU32(std::string &s, vx_uint32 v) { s.append((const char *)&v, sizeof(v)); }

std::string serialize(Env &e)
{
    std::string s;
    for (size_t out_index = 0; out_index < e.outs.size(); out_index++) {
        auto &o = e.outs[out_index];
        vx_enum type = 0;
        vxQueryReference(o.first, VX_REFERENCE_TYPE, &type, sizeof(type));
        if (o.second == kNoCompare) continue;
        if (type == VX_TYPE_IMAGE) {
            vx_image img = (vx_image)o.first;
            vx_uint32 w = 0, h = 0, m = o.second; vx_size planes = 0;
            vxQueryImage(img, VX_IMAGE_WIDTH, &w, sizeof(w));
            vxQueryImage(img, VX_IMAGE_HEIGHT, &h, sizeof(h));
            vxQueryImage(img, VX_IMAGE_PLANES, &planes, sizeof(planes));
            if (w <= 2 * m || h <= 2 * m) {
                // the margin (undefined border pixels) leaves nothing to compare at this size: say so rather than
                // comparing identical "map failed" markers
                if (e.variant == 0)
                    printf("  not compared: %s output %zu at %ux%u (margin %u leaves no pixels)\n", e.name, out_index, w, h, m);
                continue;
            }
            for (vx_uint32 p = 0; p < planes; p++) {
                vx_rectangle_t r = { m, m, w - m, h - m };
                vx_map_id id; vx_imagepatch_addressing_t a; void *ptr = nullptr;
                if (vxMapImagePatch(img, &r, p, &id, &a, &ptr, VX_READ_ONLY, VX_MEMORY_TYPE_HOST, VX_NOGAP_X) != VX_SUCCESS) { appendU32(s, 0xDEAD); continue; }
                // U1 outputs are compared from x = 0 (margin 0): pixel x is bit x % 8 of byte x / 8, and bits past the
                // last pixel of a row are padding that the kernels may leave unspecified, so they are masked
                size_t bytes = patchRowBytes(a), tail = patchRowBits(a) % 8;
                for (vx_uint32 y = 0; y < a.dim_y / a.step_y; y++) {
                    const char *row = (const char *)ptr + (size_t)y * a.stride_y;
                    s.append(row, bytes - (tail ? 1 : 0));
                    if (tail) s.push_back((char)(row[bytes - 1] & ((1 << tail) - 1)));
                }
                vxUnmapImagePatch(img, id);
            }
        }
        else if (type == VX_TYPE_SCALAR) {
            vx_uint64 v = 0;
            vxCopyScalar((vx_scalar)o.first, &v, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
            s.append((const char *)&v, sizeof(v));
        }
        else if (type == VX_TYPE_ARRAY) {
            vx_size n = 0, sz = 0;
            vxQueryArray((vx_array)o.first, VX_ARRAY_NUMITEMS, &n, sizeof(n));
            vxQueryArray((vx_array)o.first, VX_ARRAY_ITEMSIZE, &sz, sizeof(sz));
            appendU32(s, (vx_uint32)n);
            if (n) {
                std::vector<char> buf(n * sz);
                vxCopyArrayRange((vx_array)o.first, 0, n, sz, buf.data(), VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
                s.append(buf.data(), buf.size());
            }
        }
        else if (type == VX_TYPE_DISTRIBUTION) {
            vx_size bins = 0;
            vxQueryDistribution((vx_distribution)o.first, VX_DISTRIBUTION_BINS, &bins, sizeof(bins));
            std::vector<vx_int32> buf(bins);
            vxCopyDistribution((vx_distribution)o.first, buf.data(), VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
            s.append((const char *)buf.data(), buf.size() * sizeof(vx_int32));
        }
    }
    return s;
}

struct Case {
    std::string name;
    std::function<void(Env &)> build;
};

// ---------------- case table ----------------
const vx_df_image kColor[] = { VX_DF_IMAGE_RGB, VX_DF_IMAGE_RGBX, VX_DF_IMAGE_UYVY, VX_DF_IMAGE_YUYV,
                               VX_DF_IMAGE_NV12, VX_DF_IMAGE_NV21, VX_DF_IMAGE_IYUV, VX_DF_IMAGE_YUV4 };

std::string fmtName(vx_df_image f) { char b[5]; memcpy(b, &f, 4); b[4] = 0; return b; }

// U and V plane size of a format (for channel extract/combine)
void chromaSize(vx_df_image f, vx_uint32 &w, vx_uint32 &h)
{
    w = W; h = H;
    if (f == VX_DF_IMAGE_UYVY || f == VX_DF_IMAGE_YUYV) w = W / 2;
    if (f == VX_DF_IMAGE_NV12 || f == VX_DF_IMAGE_NV21 || f == VX_DF_IMAGE_IYUV) { w = W / 2; h = H / 2; }
}

std::vector<vx_enum> channelsOf(vx_df_image f)
{
    if (f == VX_DF_IMAGE_RGB) return { VX_CHANNEL_R, VX_CHANNEL_G, VX_CHANNEL_B };
    if (f == VX_DF_IMAGE_RGBX) return { VX_CHANNEL_R, VX_CHANNEL_G, VX_CHANNEL_B, VX_CHANNEL_A };
    return { VX_CHANNEL_Y, VX_CHANNEL_U, VX_CHANNEL_V };
}

vx_matrix affine(Env &e)
{
    vx_float32 m[3][2] = { { 0.95f, 0.08f }, { -0.06f, 1.04f }, { 1.7f, -0.9f } };
    vx_matrix mat = (vx_matrix)e.keep((vx_reference)vxCreateMatrix(e.ctx, VX_TYPE_FLOAT32, 2, 3));
    vxCopyMatrix(mat, m, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
    return mat;
}
vx_matrix perspective(Env &e)
{
    vx_float32 m[3][3] = { { 0.97f, 0.05f, 0.0004f }, { -0.04f, 1.02f, 0.0007f }, { 1.3f, -0.6f, 1.0f } };
    vx_matrix mat = (vx_matrix)e.keep((vx_reference)vxCreateMatrix(e.ctx, VX_TYPE_FLOAT32, 3, 3));
    vxCopyMatrix(mat, m, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
    return mat;
}
vx_remap remapTable(Env &e, vx_uint32 sw, vx_uint32 sh, vx_uint32 dw, vx_uint32 dh)
{
    vx_remap r = (vx_remap)e.keep((vx_reference)vxCreateRemap(e.ctx, sw, sh, dw, dh));
    std::vector<vx_coordinates2df_t> pts((size_t)dw * dh);
    for (vx_uint32 y = 0; y < dh; y++)
        for (vx_uint32 x = 0; x < dw; x++) {
            pts[y * dw + x].x = x * 0.93f + 1.3f + 0.2f * (y & 3);
            pts[y * dw + x].y = y * 1.07f - 0.7f + 0.1f * (x & 7);
        }
    vx_rectangle_t rect = { 0, 0, dw, dh };
    vxCopyRemapPatch(r, &rect, sizeof(vx_coordinates2df_t) * dw, pts.data(), VX_TYPE_COORDINATES2DF, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
    return r;
}

std::vector<Case> buildCases()
{
    std::vector<Case> cs;
    // color conversions (unsupported pairs fail to verify and are skipped)
    for (vx_df_image s : kColor)
        for (vx_df_image d : kColor)
            if (s != d)
                cs.push_back({ "color_convert " + fmtName(s) + "->" + fmtName(d), [s, d](Env &e) {
                    e.node(vxColorConvertNode(e.g, e.in(s), e.out(d)));
                } });
    // channel extract: one node per channel (merged into multi-output kernels) and each channel alone
    for (vx_df_image s : kColor) {
        cs.push_back({ "channel_extract all " + fmtName(s), [s](Env &e) {
            vx_image in = e.in(s);
            for (vx_enum ch : channelsOf(s)) {
                vx_uint32 w = W, h = H;
                if (ch == VX_CHANNEL_U || ch == VX_CHANNEL_V) chromaSize(s, w, h);
                e.node(vxChannelExtractNode(e.g, in, ch, e.out(VX_DF_IMAGE_U8, w, h)));
            }
        } });
        for (vx_enum ch : channelsOf(s))
            cs.push_back({ "channel_extract " + fmtName(s) + " ch" + std::to_string(ch - VX_CHANNEL_0), [s, ch](Env &e) {
                vx_uint32 w = W, h = H;
                if (ch == VX_CHANNEL_U || ch == VX_CHANNEL_V) chromaSize(s, w, h);
                e.node(vxChannelExtractNode(e.g, e.in(s), ch, e.out(VX_DF_IMAGE_U8, w, h)));
            } });
    }
    // channel combine into every color format
    for (vx_df_image d : kColor)
        cs.push_back({ "channel_combine " + fmtName(d), [d](Env &e) {
            vx_uint32 cw, ch;
            chromaSize(d, cw, ch);
            bool rgb = d == VX_DF_IMAGE_RGB || d == VX_DF_IMAGE_RGBX;
            vx_image p0 = e.in(VX_DF_IMAGE_U8);
            vx_image p1 = rgb ? e.in(VX_DF_IMAGE_U8) : e.in(VX_DF_IMAGE_U8, cw, ch);
            vx_image p2 = rgb ? e.in(VX_DF_IMAGE_U8) : e.in(VX_DF_IMAGE_U8, cw, ch);
            vx_image p3 = d == VX_DF_IMAGE_RGBX ? e.in(VX_DF_IMAGE_U8) : nullptr;
            e.node(vxChannelCombineNode(e.g, p0, p1, p2, p3, e.out(d)));
        } });
    // element-wise arithmetic and logic
    struct T3 { vx_df_image a, b, o; };
    const T3 types[] = { { VX_DF_IMAGE_U8, VX_DF_IMAGE_U8, VX_DF_IMAGE_U8 }, { VX_DF_IMAGE_U8, VX_DF_IMAGE_U8, VX_DF_IMAGE_S16 },
                         { VX_DF_IMAGE_S16, VX_DF_IMAGE_U8, VX_DF_IMAGE_S16 }, { VX_DF_IMAGE_U8, VX_DF_IMAGE_S16, VX_DF_IMAGE_S16 },
                         { VX_DF_IMAGE_S16, VX_DF_IMAGE_S16, VX_DF_IMAGE_S16 } };
    for (const T3 &t : types) {
        std::string tn = fmtName(t.a) + fmtName(t.b) + "->" + fmtName(t.o);
        cs.push_back({ "add/sub " + tn, [t](Env &e) {
            vx_image a = e.in(t.a), b = e.in(t.b);
            for (vx_enum pol : { VX_CONVERT_POLICY_WRAP, VX_CONVERT_POLICY_SATURATE }) {
                e.node(vxAddNode(e.g, a, b, pol, e.out(t.o)));
                e.node(vxSubtractNode(e.g, a, b, pol, e.out(t.o)));
            }
        } });
        for (vx_float32 scale : { 1.0f, 0.5f, 1.0f / 255.0f, 0.37f })
            cs.push_back({ "mul " + tn + " scale " + std::to_string(scale), [t, scale](Env &e) {
                vx_image a = e.in(t.a), b = e.in(t.b);
                vx_scalar s = e.sc<vx_float32>(VX_TYPE_FLOAT32, scale);
                for (vx_enum pol : { VX_CONVERT_POLICY_WRAP, VX_CONVERT_POLICY_SATURATE })
                    for (vx_enum rnd : { VX_ROUND_POLICY_TO_ZERO, VX_ROUND_POLICY_TO_NEAREST_EVEN })
                        e.node(vxMultiplyNode(e.g, a, b, s, pol, rnd, e.out(t.o)));
            } });
    }
    cs.push_back({ "absdiff U8/S16", [](Env &e) {
        e.node(vxAbsDiffNode(e.g, e.in(VX_DF_IMAGE_U8), e.in(VX_DF_IMAGE_U8), e.out(VX_DF_IMAGE_U8)));
        e.node(vxAbsDiffNode(e.g, e.in(VX_DF_IMAGE_S16), e.in(VX_DF_IMAGE_S16), e.out(VX_DF_IMAGE_S16)));
    } });
    cs.push_back({ "logic and/or/xor/not and merged nand/nor/xnor", [](Env &e) {
        vx_image a = e.in(VX_DF_IMAGE_U8), b = e.in(VX_DF_IMAGE_U8);
        e.node(vxAndNode(e.g, a, b, e.out(VX_DF_IMAGE_U8)));
        e.node(vxOrNode(e.g, a, b, e.out(VX_DF_IMAGE_U8)));
        e.node(vxXorNode(e.g, a, b, e.out(VX_DF_IMAGE_U8)));
        e.node(vxNotNode(e.g, a, e.out(VX_DF_IMAGE_U8)));
        vx_image v1 = e.virt(VX_DF_IMAGE_U8), v2 = e.virt(VX_DF_IMAGE_U8), v3 = e.virt(VX_DF_IMAGE_U8);
        e.node(vxAndNode(e.g, a, b, v1)); e.node(vxNotNode(e.g, v1, e.out(VX_DF_IMAGE_U8)));
        e.node(vxOrNode(e.g, a, b, v2));  e.node(vxNotNode(e.g, v2, e.out(VX_DF_IMAGE_U8)));
        e.node(vxXorNode(e.g, a, b, v3)); e.node(vxNotNode(e.g, v3, e.out(VX_DF_IMAGE_U8)));
    } });
    // bitwise operations on every U8/U1 mix of inputs and output (U1 needs a width that is a multiple of 8)
    for (int combo = 0; combo < 8; combo++)
        cs.push_back({ "bitwise U1/U8 combo " + std::to_string(combo), [combo](Env &e) {
            vx_df_image fa = (combo & 1) ? VX_DF_IMAGE_U1 : VX_DF_IMAGE_U8, fb = (combo & 2) ? VX_DF_IMAGE_U1 : VX_DF_IMAGE_U8;
            vx_df_image fo = (combo & 4) ? VX_DF_IMAGE_U1 : VX_DF_IMAGE_U8;
            vx_image a = e.in(fa), b = e.in(fb);
            e.node(vxAndNode(e.g, a, b, e.out(fo)));
            e.node(vxOrNode(e.g, a, b, e.out(fo)));
            e.node(vxXorNode(e.g, a, b, e.out(fo)));
            if (fa == fo) e.node(vxNotNode(e.g, a, e.out(fo)));
        } });
    cs.push_back({ "mul RGB/RGBX by U8", [](Env &e) {
        vx_scalar s = e.sc<vx_float32>(VX_TYPE_FLOAT32, 0.5f);
        e.node(vxMultiplyNode(e.g, e.in(VX_DF_IMAGE_RGB), e.in(VX_DF_IMAGE_U8), s, VX_CONVERT_POLICY_SATURATE, VX_ROUND_POLICY_TO_NEAREST_EVEN, e.out(VX_DF_IMAGE_RGB)));
        e.node(vxMultiplyNode(e.g, e.in(VX_DF_IMAGE_RGBX), e.in(VX_DF_IMAGE_U8), s, VX_CONVERT_POLICY_SATURATE, VX_ROUND_POLICY_TO_NEAREST_EVEN, e.out(VX_DF_IMAGE_RGBX)));
    } });
    cs.push_back({ "accumulate", [](Env &e) { e.node(vxAccumulateImageNode(e.g, e.in(VX_DF_IMAGE_U8), e.inout(VX_DF_IMAGE_S16))); } });
    for (vx_float32 alpha : { 0.0f, 0.25f, 1.0f })
        cs.push_back({ "accumulate weighted " + std::to_string(alpha), [alpha](Env &e) {
            e.node(vxAccumulateWeightedImageNode(e.g, e.in(VX_DF_IMAGE_U8), e.sc<vx_float32>(VX_TYPE_FLOAT32, alpha), e.inout(VX_DF_IMAGE_U8)));
        } });
    for (vx_uint32 shift : { 0u, 3u, 15u })
        cs.push_back({ "accumulate square " + std::to_string(shift), [shift](Env &e) {
            e.node(vxAccumulateSquareImageNode(e.g, e.in(VX_DF_IMAGE_U8), e.sc<vx_uint32>(VX_TYPE_UINT32, shift), e.inout(VX_DF_IMAGE_S16)));
        } });
    cs.push_back({ "weighted average", [](Env &e) {
        e.node(vxWeightedAverageNode(e.g, e.in(VX_DF_IMAGE_U8), e.sc<vx_float32>(VX_TYPE_FLOAT32, 0.3f), e.in(VX_DF_IMAGE_U8), e.out(VX_DF_IMAGE_U8)));
    } });
    // filters (undefined border: the outer pixels are not compared)
    cs.push_back({ "3x3 filters", [](Env &e) {
        vx_image a = e.in(VX_DF_IMAGE_U8);
        e.node(vxBox3x3Node(e.g, a, e.out(VX_DF_IMAGE_U8, W, H, 1)));
        e.node(vxGaussian3x3Node(e.g, a, e.out(VX_DF_IMAGE_U8, W, H, 1)));
        e.node(vxMedian3x3Node(e.g, a, e.out(VX_DF_IMAGE_U8, W, H, 1)));
        e.node(vxErode3x3Node(e.g, a, e.out(VX_DF_IMAGE_U8, W, H, 1)));
        e.node(vxDilate3x3Node(e.g, a, e.out(VX_DF_IMAGE_U8, W, H, 1)));
        e.node(vxSobel3x3Node(e.g, a, e.out(VX_DF_IMAGE_S16, W, H, 1), e.out(VX_DF_IMAGE_S16, W, H, 1)));
    } });
    cs.push_back({ "sobel x only / y only", [](Env &e) {
        vx_image a = e.in(VX_DF_IMAGE_U8);
        e.node(vxSobel3x3Node(e.g, a, e.out(VX_DF_IMAGE_S16, W, H, 1), nullptr));
        e.node(vxSobel3x3Node(e.g, a, nullptr, e.out(VX_DF_IMAGE_S16, W, H, 1)));
    } });
    cs.push_back({ "sobel + magnitude/phase (merged)", [](Env &e) {
        vx_image a = e.in(VX_DF_IMAGE_U8);
        vx_image gx = e.virt(VX_DF_IMAGE_S16), gy = e.virt(VX_DF_IMAGE_S16);
        e.node(vxSobel3x3Node(e.g, a, gx, gy));
        e.node(vxMagnitudeNode(e.g, gx, gy, e.out(VX_DF_IMAGE_S16, W, H, 1)));
        e.node(vxPhaseNode(e.g, gx, gy, e.out(VX_DF_IMAGE_U8, W, H, 1)));
    } });
    cs.push_back({ "magnitude/phase", [](Env &e) {
        vx_image gx = e.in(VX_DF_IMAGE_S16), gy = e.in(VX_DF_IMAGE_S16);
        e.node(vxMagnitudeNode(e.g, gx, gy, e.out(VX_DF_IMAGE_S16)));
        e.node(vxPhaseNode(e.g, gx, gy, e.out(VX_DF_IMAGE_U8)));
    } });
    for (int k : { 3, 5, 7 })
        cs.push_back({ "convolve " + std::to_string(k) + "x" + std::to_string(k), [k](Env &e) {
            vx_convolution c = (vx_convolution)e.keep((vx_reference)vxCreateConvolution(e.ctx, k, k));
            std::vector<vx_int16> co((size_t)k * k);
            for (int i = 0; i < k * k; i++) co[i] = (vx_int16)((i * 5) % 9 - 3);
            vxCopyConvolutionCoefficients(c, co.data(), VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
            vx_uint32 sc = 8;
            vxSetConvolutionAttribute(c, VX_CONVOLUTION_SCALE, &sc, sizeof(sc));
            vx_image a = e.in(VX_DF_IMAGE_U8);
            e.node(vxConvolveNode(e.g, a, c, e.out(VX_DF_IMAGE_U8, W, H, k / 2)));
            e.node(vxConvolveNode(e.g, a, c, e.out(VX_DF_IMAGE_S16, W, H, k / 2)));
        } });
    for (vx_enum fn : { VX_NONLINEAR_FILTER_MEDIAN, VX_NONLINEAR_FILTER_MIN, VX_NONLINEAR_FILTER_MAX })
        for (vx_enum pat : { VX_PATTERN_BOX, VX_PATTERN_CROSS, VX_PATTERN_DISK })
            for (vx_size sz : { 3, 5 })
                cs.push_back({ "nonlinear " + std::to_string(fn & 0xF) + " pattern " + std::to_string(pat & 0xF) + " " + std::to_string(sz), [fn, pat, sz](Env &e) {
                    vx_matrix m = (vx_matrix)e.keep((vx_reference)vxCreateMatrixFromPattern(e.ctx, pat, sz, sz));
                    e.node(vxNonLinearFilterNode(e.g, fn, e.in(VX_DF_IMAGE_U8), m, e.out(VX_DF_IMAGE_U8, W, H, (vx_uint32)sz / 2)));
                } });
    cs.push_back({ "convert depth", [](Env &e) {
        vx_image a = e.in(VX_DF_IMAGE_U8), b = e.in(VX_DF_IMAGE_S16);
        for (vx_int32 sh : { 0, 2, 7 }) {
            vx_scalar s = e.sc<vx_int32>(VX_TYPE_INT32, sh);
            e.node(vxConvertDepthNode(e.g, a, e.out(VX_DF_IMAGE_S16), VX_CONVERT_POLICY_SATURATE, s));
            e.node(vxConvertDepthNode(e.g, b, e.out(VX_DF_IMAGE_U8), VX_CONVERT_POLICY_SATURATE, s));
            e.node(vxConvertDepthNode(e.g, b, e.out(VX_DF_IMAGE_U8), VX_CONVERT_POLICY_WRAP, s));
        }
    } });
    cs.push_back({ "table lookup / threshold", [](Env &e) {
        vx_lut lut = (vx_lut)e.keep((vx_reference)vxCreateLUT(e.ctx, VX_TYPE_UINT8, 256));
        vx_uint8 l[256]; for (int i = 0; i < 256; i++) l[i] = (vx_uint8)(255 - i * 3);
        vxCopyLUT(lut, l, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        vx_image a = e.in(VX_DF_IMAGE_U8);
        e.node(vxTableLookupNode(e.g, a, lut, e.out(VX_DF_IMAGE_U8)));
        vx_threshold tb = (vx_threshold)e.keep((vx_reference)vxCreateThresholdForImage(e.ctx, VX_THRESHOLD_TYPE_BINARY, VX_DF_IMAGE_U8, VX_DF_IMAGE_U8));
        vx_threshold tr = (vx_threshold)e.keep((vx_reference)vxCreateThresholdForImage(e.ctx, VX_THRESHOLD_TYPE_RANGE, VX_DF_IMAGE_U8, VX_DF_IMAGE_U8));
        vx_pixel_value_t v, lo, hi; v.U8 = 100; lo.U8 = 60; hi.U8 = 180;
        vxCopyThresholdValue(tb, &v, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        vxCopyThresholdRange(tr, &lo, &hi, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        e.node(vxThresholdNode(e.g, a, tb, e.out(VX_DF_IMAGE_U8)));
        e.node(vxThresholdNode(e.g, a, tr, e.out(VX_DF_IMAGE_U8)));
    } });
    cs.push_back({ "lut S16", [](Env &e) {
        vx_lut lut = (vx_lut)e.keep((vx_reference)vxCreateLUT(e.ctx, VX_TYPE_INT16, 65536));
        std::vector<vx_int16> l(65536); for (int i = 0; i < 65536; i++) l[i] = (vx_int16)(i * 7);
        vxCopyLUT(lut, l.data(), VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        e.node(vxTableLookupNode(e.g, e.in(VX_DF_IMAGE_S16), lut, e.out(VX_DF_IMAGE_S16)));
    } });
    cs.push_back({ "histogram / equalize / integral / mean-stddev", [](Env &e) {
        vx_image a = e.in(VX_DF_IMAGE_U8);
        e.node(vxHistogramNode(e.g, a, e.outDist(16, 0, 256)));
        e.node(vxHistogramNode(e.g, a, e.outDist(256, 0, 256)));
        e.node(vxHistogramNode(e.g, a, e.outDist(10, 20, 200)));
        e.node(vxEqualizeHistNode(e.g, a, e.out(VX_DF_IMAGE_U8)));
        e.node(vxIntegralImageNode(e.g, a, e.out(VX_DF_IMAGE_U32)));
        e.node(vxMeanStdDevNode(e.g, a, e.outScalar(VX_TYPE_FLOAT32), e.outScalar(VX_TYPE_FLOAT32)));
    } });
    for (vx_df_image f : { VX_DF_IMAGE_U8, VX_DF_IMAGE_S16 })
        for (int mask = 0; mask < 16; mask++)
            cs.push_back({ "minmaxloc " + fmtName(f) + " outputs " + std::to_string(mask), [f, mask](Env &e) {
                vx_enum st = f == VX_DF_IMAGE_U8 ? VX_TYPE_UINT8 : VX_TYPE_INT16;
                e.node(vxMinMaxLocNode(e.g, e.in(f), e.outScalar(st), e.outScalar(st),
                                       (mask & 1) ? e.outArray(VX_TYPE_COORDINATES2D, 40) : nullptr,
                                       (mask & 2) ? e.outArray(VX_TYPE_COORDINATES2D, 40) : nullptr,
                                       (mask & 4) ? e.outScalar(VX_TYPE_UINT32) : nullptr,
                                       (mask & 8) ? e.outScalar(VX_TYPE_UINT32) : nullptr));
            } });
    // geometric
    for (vx_enum it : { VX_INTERPOLATION_NEAREST_NEIGHBOR, VX_INTERPOLATION_BILINEAR, VX_INTERPOLATION_AREA })
        for (int sz = 0; sz < 3; sz++)
            cs.push_back({ "scale " + std::to_string(it & 0xF) + " size " + std::to_string(sz), [it, sz](Env &e) {
                vx_uint32 dw = sz == 0 ? W / 2 : sz == 1 ? W * 2 : 46, dh = sz == 0 ? H / 2 : sz == 1 ? H * 2 : 9;
                vx_node n = e.node(vxScaleImageNode(e.g, e.in(VX_DF_IMAGE_U8), e.out(VX_DF_IMAGE_U8, dw, dh), it));
                e.border(n, VX_BORDER_REPLICATE);
                vx_node n2 = e.node(vxScaleImageNode(e.g, e.in(VX_DF_IMAGE_U8), e.out(VX_DF_IMAGE_U8, dw, dh), it));
                e.border(n2, VX_BORDER_CONSTANT, 17);
            } });
    for (vx_enum it : { VX_INTERPOLATION_NEAREST_NEIGHBOR, VX_INTERPOLATION_BILINEAR })
        for (vx_enum bm : { VX_BORDER_UNDEFINED, VX_BORDER_CONSTANT }) {
            std::string tag = std::to_string(it & 0xF) + (bm == VX_BORDER_CONSTANT ? " constant" : " undefined");
            cs.push_back({ "warp affine " + tag, [it, bm](Env &e) {
                vx_node n = e.node(vxWarpAffineNode(e.g, e.in(VX_DF_IMAGE_U8), affine(e), it, e.out(VX_DF_IMAGE_U8, W, H, bm == VX_BORDER_CONSTANT ? 0 : kNoCompare)));
                e.border(n, bm, 9);
            } });
            cs.push_back({ "warp perspective " + tag, [it, bm](Env &e) {
                vx_node n = e.node(vxWarpPerspectiveNode(e.g, e.in(VX_DF_IMAGE_U8), perspective(e), it, e.out(VX_DF_IMAGE_U8, W, H, bm == VX_BORDER_CONSTANT ? 0 : kNoCompare)));
                e.border(n, bm, 9);
            } });
            cs.push_back({ "remap " + tag, [it, bm](Env &e) {
                vx_node n = e.node(vxRemapNode(e.g, e.in(VX_DF_IMAGE_U8), remapTable(e, W, H, W, H), it, e.out(VX_DF_IMAGE_U8, W, H, bm == VX_BORDER_CONSTANT ? 0 : kNoCompare)));
                e.border(n, bm, 9);
            } });
            for (vx_df_image f : { VX_DF_IMAGE_RGB, VX_DF_IMAGE_RGBX })
                cs.push_back({ "remap " + fmtName(f) + " " + tag, [it, bm, f](Env &e) {
                    vx_node n = e.node(vxRemapNode(e.g, e.in(f), remapTable(e, W, H, W, H), it, e.out(f, W, H, bm == VX_BORDER_CONSTANT ? 0 : kNoCompare)));
                    e.border(n, bm, 9);
                } });
        }
    // features
    cs.push_back({ "canny / fast / harris", [](Env &e) {
        vx_image a = e.in(VX_DF_IMAGE_U8);
        vx_threshold t = (vx_threshold)e.keep((vx_reference)vxCreateThresholdForImage(e.ctx, VX_THRESHOLD_TYPE_RANGE, VX_DF_IMAGE_U8, VX_DF_IMAGE_U8));
        vx_pixel_value_t lo, hi; lo.U8 = 40; hi.U8 = 120;
        vxCopyThresholdRange(t, &lo, &hi, VX_WRITE_ONLY, VX_MEMORY_TYPE_HOST);
        for (vx_int32 gs : { 3, 5, 7 })
            for (vx_enum norm : { VX_NORM_L1, VX_NORM_L2 })
                e.node(vxCannyEdgeDetectorNode(e.g, a, t, gs, norm, e.out(VX_DF_IMAGE_U8, W, H, 4)));
        for (vx_bool nms : { vx_false_e, vx_true_e })
            e.node(vxFastCornersNode(e.g, a, e.sc<vx_float32>(VX_TYPE_FLOAT32, 20.0f), nms, e.outArray(VX_TYPE_KEYPOINT, 200), e.outScalar(VX_TYPE_SIZE)));
        for (vx_int32 gs : { 3, 5, 7 })
            e.node(vxHarrisCornersNode(e.g, a, e.sc<vx_float32>(VX_TYPE_FLOAT32, 0.0005f), e.sc<vx_float32>(VX_TYPE_FLOAT32, 2.0f),
                                       e.sc<vx_float32>(VX_TYPE_FLOAT32, 0.04f), gs, 3, e.outArray(VX_TYPE_KEYPOINT, 200), e.outScalar(VX_TYPE_SIZE)));
    } });
    return cs;
}

// ---------------- child / parent ----------------
bool writeAll(int fd, const void *p, size_t n)
{
    const char *c = (const char *)p;
    while (n) { ssize_t k = write(fd, c, n); if (k <= 0) return false; c += k; n -= (size_t)k; }
    return true;
}

// child: run variants [start, kVariants) of one case, send "<verify> <process> <len> <bytes>" per variant
void runChild(const Case &c, int fd, int start)
{
    vx_context ctx = ceCreateContext();
    for (int v = start; v < kVariants; v++) {
        Env e; e.ctx = ctx; e.variant = v; e.name = c.name.c_str();
        e.g = vxCreateGraph(ctx);
        c.build(e);
        vx_int32 vs = vxVerifyGraph(e.g), ps = -999;
        std::string data;
        if (vs == VX_SUCCESS) {
            ps = vxProcessGraph(e.g);
            if (ps == VX_SUCCESS) ps = vxProcessGraph(e.g);   // twice: the second run must not change anything
            if (ps == VX_SUCCESS) data = serialize(e);
        }
        vx_uint32 len = (vx_uint32)data.size();
        writeAll(fd, &vs, sizeof(vs)); writeAll(fd, &ps, sizeof(ps)); writeAll(fd, &len, sizeof(len));
        writeAll(fd, data.data(), len);
        for (auto it = e.refs.rbegin(); it != e.refs.rend(); ++it) vxReleaseReference(&*it);
        vxReleaseGraph(&e.g);
        if (vs != VX_SUCCESS && v == 0) break;       // unsupported combination: nothing to compare
    }
    vxReleaseContext(&ctx);
}

bool readAll(int fd, void *p, size_t n)
{
    char *c = (char *)p;
    while (n) { ssize_t k = read(fd, c, n); if (k <= 0) return false; c += k; n -= (size_t)k; }
    return true;
}

struct Res { vx_int32 vs = -1, ps = -1; std::string data; bool got = false; int signal = 0; };

// exit() runs the profile writer; if that hangs or faults (e.g. on a corrupted heap) the watchdog or the
// second signal leaves with _exit()
volatile sig_atomic_t g_crashing = 0;
void onCrash(int sig)
{
    if (g_crashing) _exit(128 + sig);
    g_crashing = 1;
    alarm(15);
    exit(128 + sig);
}

// status of a worker that died after it had sent every result (while releasing objects or writing its profile)
struct Teardown { int status = 0; int variant = 0; };

// run the variants of a case; a child that dies is restarted after the variant it died in
Teardown runCase(const Case &c, Res res[kVariants])
{
    Teardown td;
    int start = 0;
    while (start < kVariants) {
        int fds[2];
        if (pipe(fds) != 0) { td.status = -1; return td; }
        fflush(stdout);
        pid_t pid = fork();
        if (pid == 0) {
            close(fds[0]);
            // a crash leaves through exit() so the coverage profile of the child is still written
            for (int sig : { SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT, SIGALRM }) ceInstallHandler(sig, onCrash);
            alarm(120);
            runChild(c, fds[1], start);
            close(fds[1]);
            exit(0);                                     // exit(), not _exit(): writes the coverage profile
        }
        close(fds[1]);
        int v = start;
        for (; v < kVariants; v++) {
            vx_uint32 len = 0;
            if (!readAll(fds[0], &res[v].vs, sizeof(vx_int32)) || !readAll(fds[0], &res[v].ps, sizeof(vx_int32)) ||
                !readAll(fds[0], &len, sizeof(len)))
                break;
            res[v].data.resize(len);
            if (len && !readAll(fds[0], &res[v].data[0], len)) break;
            res[v].got = true;
            if (v == 0 && res[0].vs != VX_SUCCESS) { v = kVariants; break; }
        }
        close(fds[0]);
        int st = 0;
        waitpid(pid, &st, 0);
        bool died = WIFSIGNALED(st) || (WIFEXITED(st) && WEXITSTATUS(st) != 0);
        int code = WIFSIGNALED(st) ? WTERMSIG(st) : WEXITSTATUS(st) > 128 ? WEXITSTATUS(st) - 128 : 1000 + WEXITSTATUS(st);
        if (died && v >= kVariants) {   // every result arrived, then the worker died: still a failure of that worker
            td.status = code;
            // the last worker ran through the last variant, unless only the aligned one ran (unsupported case)
            td.variant = (res[0].got && res[0].vs != VX_SUCCESS) ? 0 : kVariants - 1;
        }
        if (!died || v >= kVariants) break;
        res[v].signal = code;
        start = v + 1;
    }
    return td;
}

// Cases whose unaligned variants currently crash or differ (product defects, reported upstream):
//   ROCm/MIVisionX#1941 - CPU kernels use aligned SSE loads/stores (_mm_load_si128/_mm_store_si128) on rows that are only
//                         16-byte aligned when the library allocated the image; some unaligned fallbacks compute wrong pixels
//   ROCm/MIVisionX#1942 - bilinear warp with a constant border reads x+1 / y+1 outside the image (CPU and HIP)
//   ROCm/MIVisionX#1943 - HIP convolve drops the first pixels of row 0 for host-handle inputs (gpu_buffer_offset 0)
// Failures of these cases in variants 1..3 are printed as KNOWN; CE_UNALIGNED_STRICT=1 fails on them.
const char *const kKnownUnaligned[] = {
    "color_convert", "channel_extract all", "channel_combine NV", "mul ", "logic ", "accumulate", "3x3 filters",   // #1941
    "sobel + magnitude/phase", "convolve 3x3", "convolve 5x5", "convolve 7x7", "nonlinear ", "minmaxloc ",       // #1941, #1943
    "canny / fast / harris",                                                                                    // #1941
    "warp affine 1 constant", "warp perspective 1 constant",                                                    // #1942
    "histogram / equalize",   // only in this combined graph at width 136; not reproduced with single vxu calls
};

bool knownUnaligned(const std::string &name)
{
    if (getenv("CE_UNALIGNED_STRICT") && atoi(getenv("CE_UNALIGNED_STRICT")) > 0) return false;
    for (const char *k : kKnownUnaligned)
        if (name.compare(0, strlen(k), k) == 0) return true;
    return false;
}

} // namespace

void section_unaligned()
{
    std::vector<Case> cases = buildCases();
    const char *only = getenv("CE_UNALIGNED_CASES");      // substring filter for debugging
    int ran = 0, unsupported = 0, known = 0;
    // geometries: a main SIMD loop plus a remainder, no main loop at all (width < 16), several iterations,
    // and a width that is a multiple of 8 but not of 16 (U1 images)
    const vx_uint32 kSizes[][2] = { { 70, 12 }, { 14, 6 }, { 132, 10 }, { 136, 8 } };
    for (auto &sz : kSizes) {
        W = sz[0]; H = sz[1];
        for (const Case &c : cases) {
            if (only && *only && c.name.find(only) == std::string::npos) continue;
            Res res[kVariants];
            Teardown td = runCase(c, res);
            bool isKnown = knownUnaligned(c.name);
            // a failure of an unaligned variant: a check failure, or a KNOWN line for the listed cases
            auto report = [&](int v, bool ok, const char *what, long a, long b) {
                if (ok) { g_pass++; return; }
                if (v > 0 && isKnown) {
                    known++;
                    printf("KNOWN %s %ux%u: variant %d %s (%ld, %ld)\n", c.name.c_str(), W, H, v, what, a, b);
                    return;
                }
                CHECK(false, "%s %ux%u: variant %d %s (%ld, %ld)", c.name.c_str(), W, H, v, what, a, b);
            };
            for (int v = 0; v < kVariants; v++)
                report(v, !res[v].signal, "crashed (signal, 0)", res[v].signal, 0);
            // counted only when it happens, so the check totals do not change
            if (td.status) report(td.variant, false, "worker died after sending its results (signal or 1000+exit code, 0)", td.status, 0);
            if (res[0].got && res[0].vs != VX_SUCCESS) {
                unsupported++;
                if (g_verbose) printf("  %-50s %ux%u unsupported (verify %d)\n", c.name.c_str(), W, H, res[0].vs);
                continue;
            }
            if (!res[0].got) continue;
            ran++;
            CHECK(res[0].ps == VX_SUCCESS, "%s %ux%u: aligned process -> %d", c.name.c_str(), W, H, res[0].ps);
            for (int v = 1; v < kVariants; v++) {
                if (!res[v].got) continue;
                report(v, res[v].vs == VX_SUCCESS, "verify (status, 0)", res[v].vs, 0);
                report(v, res[v].ps == res[0].ps, "process (status, aligned status)", res[v].ps, res[0].ps);
                if (res[v].ps == VX_SUCCESS && res[0].ps == VX_SUCCESS) {
                    size_t first = 0;
                    while (first < res[0].data.size() && first < res[v].data.size() && res[0].data[first] == res[v].data[first]) first++;
                    report(v, res[v].data == res[0].data, "output differs from the aligned run (first byte, size)", (long)first, (long)res[0].data.size());
                }
            }
            if (g_verbose) printf("  %-50s %ux%u done\n", c.name.c_str(), W, H);
        }
    }
    printf("  unaligned: %d case runs compared, %d unsupported skipped, %d known unaligned-buffer defects\n",
           ran, unsupported, known);
}
