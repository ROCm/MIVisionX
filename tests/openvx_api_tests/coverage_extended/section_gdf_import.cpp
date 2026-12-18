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

// Section gdf_import: the AMD GDF text importer/exporter (VX_GRAPH_ATTRIBUTE_AMD_IMPORT_FROM_TEXT /
// EXPORT_TO_TEXT): variables, expressions, for/if/macro/alias/file/set-args/directive/type/affinity
// commands, every data-description type, node attributes, the data-registry callback, every parser
// error path, and an export -> re-import round trip.
#include "coverage_extended.h"
#include <map>
#include <set>

namespace {

// Objects declared as "data <name> = <desc>:<app-params>" are reported to the application,
// which then owns one external reference to each of them (released in the destructor).
struct Registry {
    std::map<std::string, std::string> params;
    std::map<std::string, vx_reference> refs;
    ~Registry() { for (auto &kv : refs) vxReleaseReference(&kv.second); }
};

void VX_CALLBACK registryCallback(void *obj, vx_reference ref, const char *name, const char *app_params)
{
    Registry *r = static_cast<Registry *>(obj);
    r->params[name] = app_params;
    if (r->refs.count(name)) vxReleaseReference(&r->refs[name]);
    r->refs[name] = ref;
}

vx_status importText(vx_graph graph, const std::string &text, Registry *reg = nullptr,
                     vx_reference *refs = nullptr, vx_uint32 num_ref = 0, vx_int32 dump = 0)
{
    AgoGraphImportInfo info = {};
    info.text = (vx_char *)text.c_str();
    info.num_ref = num_ref;
    info.ref = refs;
    info.dumpToConsole = dump;
    info.data_registry_callback_f = reg ? registryCallback : nullptr;
    info.data_registry_callback_obj = reg;
    return vxSetGraphAttribute(graph, VX_GRAPH_ATTRIBUTE_AMD_IMPORT_FROM_TEXT, &info, sizeof(info));
}

// import text into a brand new graph and return the import status
vx_status importIntoNewGraph(vx_context ctx, const std::string &text, vx_reference *refs = nullptr, vx_uint32 num_ref = 0)
{
    vx_graph g = vxCreateGraph(ctx);
    vx_status s = importText(g, text, nullptr, refs, num_ref);
    vxReleaseGraph(&g);
    return s;
}

struct ExportArg { vx_graph graph; vx_status status; };
void exportToStdout(void *p)
{
    ExportArg *a = static_cast<ExportArg *>(p);
    AgoGraphExportInfo info = {};
    strcpy(info.fileName, "stdout");
    strcpy(info.comment, "coverage_extended");
    a->status = vxSetGraphAttribute(a->graph, VX_GRAPH_ATTRIBUTE_AMD_EXPORT_TO_TEXT, &info, sizeof(info));
}

vx_int32 readScalarI32(vx_scalar s)
{
    vx_int32 v = -12345;
    vxCopyScalar(s, &v, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
    return v;
}

// ---------------------------------------------------------------------------------------------
// 1. one large valid GDF exercising every control construct and checking the results
void testControlConstructs(vx_context ctx)
{
    std::string sub = ceTempPath("sub.gdf");
    // sub-graph loaded through the "file" command; SUBW comes from /def-var on the file line
    if (!ceWriteFile(sub, "def-var-default SUBW 8\ndata cc_sub = scalar:INT32,$SUBW:from_file\n")) CHECK(false, "write %s", sub.c_str());
    std::string gdf =
        "# comment line, followed by an empty line\n"
        "\n"
        "def-var W 64\n"
        "def-var H 48\n"
        "def-var-default W 999\n"                   // ignored: W exists
        "def-var-default DEFV 7\n"
        "def-var EXPR (8+4)*2-6/3\n"                // = 22
        "def-var EMPTYVAR\n"
        "data cc_in = image:U008,$W,$H:input\n"
        "data cc_out = image:U008,$W,\\\n"          // line continuation
        "$H:output\n"
        "def-var IW WIDTH(cc_in)\n"
        "def-var IH HEIGHT(cc_in)\n"
        "def-var IFMT FORMAT(cc_in)\n"
        "data cc_pyr = pyramid:U008,$W,$H,3,HALF:pyr\n"
        "def-var PW WIDTH(cc_pyr)\n"
        "def-var PH HEIGHT(cc_pyr)\n"
        "def-var PFMT FORMAT(cc_pyr)\n"
        "data cc_expr = scalar:INT32,$EXPR:expr\n"
        "data cc_defv = scalar:INT32,$DEFV:defv\n"
        "data cc_iw = scalar:INT32,$IW:iw\n"
        "data cc_ph = scalar:INT32,$PH:ph\n"
        "data cc_fmt = scalar:DF_IMAGE,$PFMT:fmt\n"
        "affinity CPU\n"
        // if / elseif / else with every comparison operator
        "if $W == 64\n"   "data cc_if_a = scalar:UINT32,1:if_a\n"
        "elseif $W != 64\n" "data cc_if_b = scalar:UINT32,2:if_b\n"
        "else\n"            "data cc_if_c = scalar:UINT32,3:if_c\n"
        "endif\n"
        "if $W < 10\n"      "data cc_lt = scalar:UINT32,1:lt\n"
        "elseif $W > 10\n"  "data cc_gt = scalar:UINT32,2:gt\n"
        "endif\n"
        "if $W <= 10\n"     "data cc_le = scalar:UINT32,1:le\n"
        "elseif $W >= 1000\n" "data cc_ge = scalar:UINT32,2:ge\n"
        "else\n"            "data cc_else = scalar:UINT32,3:else\n"
        "endif\n"
        "if 1 == 1\n" "if 2 == 3\n" "data cc_nested_bad = scalar:UINT32,1:nb\n" "else\n" "data cc_nested_ok = scalar:UINT32,1:nok\n" "endif\n" "endif\n"
        // for loops with step and {i+/-k} expressions
        "for i in 0:2,1\n"
        "data cc_f{i} = image-virtual:U008,$W,$H\n"
        "endfor\n"
        "for j in 0:4,2\n"
        "data cc_step{j+1} = scalar:UINT32,{j-0}:step{j}\n"
        "endfor\n"
        "alias CCSRC cc_in\n"
        "node org.khronos.openvx.box_3x3 CCSRC cc_f0 attr:BORDER_MODE:UNDEFINED attr:AFFINITY:CPU\n"
        "for i in 1:2\n"
        "node org.khronos.openvx.gaussian_3x3 cc_f{i-1} cc_f{i} attr:BORDER_MODE:UNDEFINED attr:AFFINITY:CPU0,1\n"
        "endfor\n"
        "data cc_const = image:U008,$W,$H\n"
        "node org.khronos.openvx.not cc_in cc_const attr:BORDER_MODE:CONSTANT,0x7f\n"
        "data cc_repl = image:U008,$W,$H\n"
        "node org.khronos.openvx.not cc_in cc_repl attr:BORDER_MODE:REPLICATE\n"
        "data cc_mid = image-virtual:U008,$W,$H\n"
        "node org.khronos.openvx.median_3x3 cc_f2 cc_mid attr:BORDER_MODE:UNDEFINED attr:AFFINITY:GPU\n"
        // macro with $1/$2 arguments and $! local names
        "def-macro cc_twice_not\n"
        "data $!tmp = image-virtual:U008,$W,$H\n"
        "node org.khronos.openvx.not $1 $!tmp\n"
        "node org.khronos.openvx.not $!tmp $2\n"
        "endmacro\n"
        "macro cc_twice_not cc_mid cc_out\n"
        "file " + sub + " /def-var:SUBW=12\n"
        "type cc_struct userstruct:24\n"
        "affinity GPU\n"
        "affinity NONE\n"
        // NOTE: "exit" only leaves the per-line for-construct loop in agoReadGraphFromStringInternal, so
        // the importer keeps reading the lines that follow it. It is placed last so that does not matter.
        "exit\n";
    Registry reg;
    vx_graph g = vxCreateGraph(ctx);
    vx_status s = importText(g, gdf, &reg);
    CHECK(s == VX_SUCCESS, "control-construct GDF import -> %d", (int)s);
    remove(sub.c_str());
    if (s != VX_SUCCESS) { vxReleaseGraph(&g); return; }

    // the data-registry callback reports every object declared with an application parameter
    auto has = [&](const char *n) { return reg.params.count(n) > 0; };
    CHECK(has("cc_in") && reg.params["cc_in"] == "input", "registry callback param for cc_in");
    CHECK(has("cc_out") && reg.params["cc_out"] == "output", "line continuation + registry for cc_out");
    CHECK(has("cc_if_a") && !has("cc_if_b") && !has("cc_if_c"), "if/elseif/else picked the if branch");
    CHECK(!has("cc_lt") && has("cc_gt"), "elseif branch taken");
    CHECK(!has("cc_le") && !has("cc_ge") && has("cc_else"), "else branch taken");
    CHECK(has("cc_nested_ok") && !has("cc_nested_bad"), "nested if/else");
    CHECK(has("cc_step1") && has("cc_step3") && has("cc_step5") && !has("cc_step2"), "for loop with step 2");
    CHECK(has("cc_sub") && reg.params["cc_sub"] == "from_file", "file command loaded sub-graph");

    // the values computed by the importer are visible through the API
    for (auto &kv : std::vector<std::pair<std::string, vx_int32>>{
             {"cc_expr", 22}, {"cc_defv", 7}, {"cc_iw", 64}, {"cc_ph", 48}, {"cc_sub", 12}}) {
        if (!reg.refs.count(kv.first)) { CHECK(false, "%s not reported by the registry callback", kv.first.c_str()); continue; }
        vx_int32 v = readScalarI32((vx_scalar)reg.refs[kv.first]);
        CHECK(v == kv.second, "%s = %d, expected %d", kv.first.c_str(), v, kv.second);
    }
    if (reg.refs.count("cc_fmt")) {
        vx_df_image fmt = 0;
        vxCopyScalar((vx_scalar)reg.refs["cc_fmt"], &fmt, VX_READ_ONLY, VX_MEMORY_TYPE_HOST);
        CHECK(fmt == VX_DF_IMAGE_U8, "FORMAT(pyramid) = 0x%08x, expected U008", (unsigned)fmt);
    }
    // process the imported graph on the default target
    CHECK_OK(vxProcessGraph(g));

    // export the graph to text and import it back into a fresh context (round trip)
    ExportArg ea = { g, VX_FAILURE };
    std::string text = ceCaptureStdout(exportToStdout, &ea);
    if (getenv("CE_DUMP_EXPORT")) printf("---- exported text ----\n%s\n----------------\n", text.c_str());
    CHECK(ea.status == VX_SUCCESS, "export to stdout -> %d", (int)ea.status);
    // the export is of the optimized graph: built-in nodes are lowered to AMD kernels and the
    // macro's back-to-back "not" pair cancels out, so cc_f2 feeds the median node directly
    CHECK(text.find("node com.amd.openvx.Box_U8_U8_3x3 cc_f0 cc_in") != std::string::npos, "export has the lowered box node");
    // the node asks for the GPU; a library without a GPU backend places it on the CPU
    std::string median = std::string("node com.amd.openvx.Median_U8_U8_3x3 cc_out cc_f2 attr:AFFINITY:") +
                         ((ENABLE_HIP || ENABLE_OPENCL) ? "GPU" : "CPU");
    CHECK(text.find(median) != std::string::npos, "export has \"%s\" (not-not pair removed)", median.c_str());
    CHECK(text.find("attr:BORDER_MODE:CONSTANT,0x0000007f") != std::string::npos, "export keeps the constant border value");
    CHECK(text.find("data cc_expr = scalar:INT32,22") != std::string::npos, "export has the evaluated expression");
    CHECK(text.find("type cc_struct userstruct:24") != std::string::npos, "export has the user struct");
    vxReleaseGraph(&g);
    if (!text.empty()) {
        vx_context ctx2 = ceCreateContext();
        vx_graph g2 = vxCreateGraph(ctx2);
        vx_status s2 = importText(g2, text);
        CHECK(s2 == VX_SUCCESS, "re-import of exported GDF -> %d", (int)s2);
        if (s2 == VX_SUCCESS) CHECK_OK(vxProcessGraph(g2));
        else if (g_verbose) printf("---- exported text ----\n%s\n-----------------------\n", text.c_str());
        vxReleaseGraph(&g2);
        vxReleaseContext(&ctx2);
    }
}

// 2. application references: $N, alias to $N, set-args, WIDTH($N), dumpToConsole
void testAppReferences(vx_context ctx)
{
    vx_image in = vxCreateImage(ctx, 32, 16, VX_DF_IMAGE_U8);
    vx_image out = vxCreateImage(ctx, 32, 16, VX_DF_IMAGE_U8);
    vx_reference refs[4] = { (vx_reference)in, (vx_reference)out, nullptr, nullptr };
    vx_graph g = vxCreateGraph(ctx);
    std::string gdf =
        "alias ARGIN $1\n"
        "def-var AW WIDTH($1)\n"
        "data ar_w = scalar:INT32,$AW\n"
        "node org.khronos.openvx.not ARGIN $2\n";
    vx_status s = importText(g, gdf, nullptr, refs, 4, 1 /* dump lines to the log */);
    CHECK(s == VX_SUCCESS, "import with application references -> %d", (int)s);
    if (s == VX_SUCCESS) CHECK_OK(vxProcessGraph(g));
    vxReleaseGraph(&g);

    // set-args replaces the reference table
    g = vxCreateGraph(ctx);
    s = importText(g,
        "set-args image:U008,16,16 image:U008,16,16\n"
        "node org.khronos.openvx.not $1 $2\n", nullptr, refs, 4);
    CHECK(s == VX_SUCCESS, "set-args import -> %d", (int)s);
    vxReleaseGraph(&g);
    vxReleaseImage(&in);
    vxReleaseImage(&out);
}

// 3. every data-description type, one graph per description so a failure is isolated
void testDescriptions(vx_context ctx)
{
    struct D { const char *desc; bool ok; };
    const D descs[] = {
        { "image:U008,16,16", true }, { "image:U016,16,16", true }, { "image:S016,16,16", true },
        { "image:U032,16,16", true }, { "image:S032,16,16", true }, { "image:RGB2,16,16", true },
        { "image:RGBX,16,16", true }, { "image:RGBA,16,16", true }, { "image:NV12,16,16", true },
        { "image:NV21,16,16", true }, { "image:IYUV,16,16", true }, { "image:YUV4,16,16", true },
        { "image:UYVY,16,16", true }, { "image:YUYV,16,16", true },
        { "image-virtual:U008,16,16", true }, { "image-virtual:VIRT,0,0", true },
        { "image-uniform:U008,16,16,7", true }, { "image-uniform:U016,16,16,7", true },
        { "image-uniform:S016,16,16,7", true }, { "image-uniform:U032,16,16,7", true },
        { "image-uniform:S032,16,16,7", true }, { "image-uniform:RGB2,16,16,1,2,3", true },
        { "image-uniform:RGBX,16,16,1,2,3,4", true }, { "image-uniform:NV12,16,16,10,20,30", true },
        { "image-uniform:NV21,16,16,10,20,30", true }, { "image-uniform:IYUV,16,16,10,20,30", true },
        { "image-uniform:YUV4,16,16,10,20,30", true }, { "image-uniform:UYVY,16,16,10,20,30", true },
        { "image-uniform:YUYV,16,16,10,20,30", true }, { "image-uniform-virtual:U008,16,16,3", true },
        { "pyramid:U008,32,32,3,HALF", true }, { "pyramid:U008,32,32,3,ORB", true },
        { "pyramid:U008,32,32,2,0.75", true }, { "pyramid-virtual:U008,32,32,3,HALF", true },
        { "pyramid-virtual:VIRT,0,0,3,HALF", true },
        { "delay:2,[image:U008,16,16]", true }, { "delay:3,[scalar:UINT32,1]", true },
        { "objectarray:3,[image:U008,8,8]", true }, { "objectarray:2,[scalar:UINT32,0]", true },
        { "objectarray-virtual:2,[image-virtual:U008,8,8]", true },
        { "distribution:16,0,256", true }, { "distribution-virtual:16,0,256", true },
        { "lut:UINT8,256", true }, { "lut:INT16,65536", true }, { "lut-virtual:UINT8,256", true },
        { "threshold:BINARY,UINT8", true }, { "threshold:RANGE,UINT8", true },
        { "threshold:BINARY,UINT8:I=U008,O=U008", true }, { "threshold-virtual:BINARY,UINT8", true },
        { "convolution:3,3", true }, { "convolution:5,3,16", true }, { "convolution-virtual:3,3", true },
        { "matrix:INT32,3,3", true }, { "matrix:FLOAT32,2,3", true }, { "matrix:UINT8,3,3", true },
        { "matrix-virtual:FLOAT32,3,3", true },
        { "remap:16,16,8,8", true }, { "remap-virtual:16,16,8,8", true },
        { "array:KEYPOINT,100", true }, { "array:RECTANGLE,10", true }, { "array:COORDINATES2D,10", true },
        { "array:COORDINATES3D,10", true }, { "array:UINT8,10", true }, { "array:FLOAT32,10", true },
        { "array-virtual:KEYPOINT,100", true }, { "array-virtual:0,0", true },
        { "scalar:UINT32,5", true }, { "scalar:INT32,-5", true }, { "scalar:UINT16,5", true },
        { "scalar:INT16,-5", true }, { "scalar:UINT8,5", true }, { "scalar:INT8,-5", true },
        { "scalar:CHAR,65", true }, { "scalar:FLOAT32,1.5", true }, { "scalar:FLOAT16,15360", true },
        { "scalar:BOOL,1", true }, { "scalar:SIZE,99", true }, { "scalar:ENUM,BINARY", true },
        { "scalar:ENUM,0x3001", true }, { "scalar:DF_IMAGE,U008", true }, { "scalar:FLOAT64,2.25", true },
        { "scalar:INT64,-7", true }, { "scalar:UINT64,7", true }, { "scalar:STRING,hello", true },
        { "scalar:RECTANGLE,0", true }, { "scalar:KEYPOINT,0", true }, { "scalar:COORDINATES2D,0", true },
        { "scalar:COORDINATES3D,0", true }, { "scalar-virtual:UINT32,0", true },
        { "tensor:3,{4,5,6},INT16,8", true }, { "tensor:2,{4,4},FLOAT32", true },
        { "tensor:2,{4,4},UINT8,0", true }, { "tensor:2,{4,4},FLOAT16", true }, { "tensor:2,{8,2},INT32,0", true },
        { "tensor:2,{8,2},UINT32,0", true }, { "tensor:2,{8,2},INT8,0", true }, { "tensor:2,{8,2},UINT16,0", true },
        { "tensor:2,{8,2},INT64,0", true }, { "tensor:2,{8,2},BOOL,0", true },
        { "tensor-virtual:2,{4,4},FLOAT32", true },
        { "ago-meanstddev-data:", true }, { "ago-meanstddev-data-virtual:", true },
        { "ago-minmaxloc-data:", true }, { "ago-minmaxloc-data-virtual:", true },
        { "ago-canny-stack:1000", true }, { "ago-canny-stack-virtual:1000", true },
        { "ago-scale-matrix:0.5,0.5,0,0", true }, { "ago-scale-matrix-virtual:0.5,0.5,0,0", true },
        // invalid descriptions: the importer must reject them cleanly
        { "image:U008,16", false }, { "image:ZZZZ,16,16", false }, { "pyramid:U008,32,32,3,SIDEWAYS", false },
        { "delay:0,[image:U008,16,16]", false }, { "delay:2,image:U008,16,16", false },
        { "objectarray:0,[image:U008,8,8]", false }, { "distribution:16,0", false },
        { "lut:NOSUCHTYPE,256", false }, { "lut:UINT8", false }, { "threshold:WEIRD,UINT8", false },
        { "convolution:3", false }, { "matrix:NOSUCHTYPE,3,3", false }, { "remap:16,16,8", false },
        { "scalar:UINT32", false }, { "scalar:NOSUCHTYPE,1", false }, { "scalar:ENUM,not_an_enum", false },
        { "tensor:0,{},INT16,0", false }, { "tensor:9,{1,1,1,1,1,1,1,1,1},INT16,0", false },
        { "tensor:2,{4,4},NOSUCHTYPE,0", false }, { "tensor:2,4,4,INT16,0", false },
        { "tensor:2,{4,4}INT16,0", false }, { "tensor:2,{4,4},INT16", false },
        { "ago-canny-stack:", false }, { "ago-scale-matrix:0.5,0.5", false }, { "nosuchtype:1", false },
    };
    for (const D &d : descs) {
        std::string gdf = std::string("data dd_a = image:U008,16,16\ndata dd_b = image:U008,16,16\n"
                                      "node org.khronos.openvx.not dd_a dd_b\ndata dd_x = ") + d.desc + "\n";
        vx_status s = importIntoNewGraph(ctx, gdf);
        CHECK((s == VX_SUCCESS) == d.ok, "description '%s' expected %s, import -> %d", d.desc, d.ok ? "success" : "failure", (int)s);
    }
    // tensor-from-roi and image-roi need a named master object
    vx_status s = importIntoNewGraph(ctx,
        "data tr_master = tensor:3,{8,8,4},INT16,8\n"
        "data tr_roi = tensor-from-roi:tr_master,3,{1,1,0},{5,5,2}\n"
        "data tr_roi2 = tensor-from-roi:tr_roi,3,{1,1,0},{3,3,1}\n"
        "data ir_master = image:U008,32,32\n"
        "data ir_roi = image-roi:ir_master,4,4,20,20\n"
        "data ir_out = image:U008,16,16\n"
        "node org.khronos.openvx.not ir_roi ir_out\n");
    CHECK(s == VX_SUCCESS, "tensor-from-roi / image-roi import -> %d", (int)s);
    s = importIntoNewGraph(ctx,
        "data tr_m2 = tensor:3,{8,8,4},INT16,8\n"
        "data tr_bad = tensor-from-roi:tr_m2,2,{1,1},{5,5}\n");   // dims mismatch with master
    CHECK(s != VX_SUCCESS, "tensor-from-roi with mismatched dims must fail -> %d", (int)s);
    // NOTE: tensor-from-roi with an unknown master name dereferences NULL in agoGetDataFromDescription
    // (ago_util.cpp: agoAddLogEntry(&dataMaster->ref, ...) with dataMaster == NULL), so it is not tested here.
}

// 4. every parser error path must fail cleanly
void testParserErrors(vx_context ctx)
{
    std::string sub = ceTempPath("err.gdf");
    if (!ceWriteFile(sub, "data pe_sub = scalar:UINT32,1\n")) CHECK(false, "write %s", sub.c_str());
    const char *ab = "data pe_a = image:U008,16,16\ndata pe_b = image:U008,16,16\n";
    std::vector<std::pair<const char *, std::string>> cases = {
        { "invalid for syntax",          "for i in 3\n" },
        { "invalid for step",            "for i in 0:3,0\n" },
        { "invalid if operator",         "if 1 ~= 2\n" },
        { "else without if",             "else\n" },
        { "endif without if",            "endif\n" },
        { "unsupported data type",       "data pe_x = bogus:1\n" },
        { "unknown kernel",              std::string(ab) + "node com.amd.openvx.NoSuchKernel pe_a pe_b\n" },
        { "unknown macro",               "macro pe_no_such_macro pe_a pe_b\n" },
        { "missing file",                "file /nonexistent_dir/pe_missing.gdf\n" },
        { "invalid border mode",         std::string(ab) + "node org.khronos.openvx.not pe_a pe_b attr:BORDER_MODE:WEIRD\n" },
        { "invalid affinity",            std::string(ab) + "node org.khronos.openvx.not pe_a pe_b attr:AFFINITY:DSP\n" },
        { "lowercase variable name",     "def-var lower 5\n" },
        { "bad character in variable",   "def-var BAD-NAME 5\n" },
        { "duplicate variable",          "def-var PEDUP 1\ndef-var PEDUP 2\n" },
        { "WIDTH of unknown object",     "def-var PEW WIDTH(pe_nosuch)\n" },
        { "WIDTH of missing argument",   "def-var PEW WIDTH($3)\n" },
        { "HEIGHT of a scalar",          "data pe_s = scalar:UINT32,1\ndef-var PEH HEIGHT(pe_s)\n" },
        { "invalid alias name",          "alias 1bad pe_a\n" },
        { "duplicate alias",             "alias PEAL pe_a\nalias PEAL pe_b\n" },
        { "set-args too many",           "set-args image:U008,8,8 image:U008,8,8 image:U008,8,8\n" },
        { "set-args invalid object",     "set-args bogus:1\n" },
        { "directive unknown object",    "directive pe_nosuch VX_DIRECTIVE_ENABLE_PERFORMANCE\n" },
        { "directive invalid value",     std::string(ab) + "directive pe_a 0\n" },
        { "syntax error",                "this is not a gdf command\n" },
        { "duplicate macro",             "def-macro pe_mac_dup\nendmacro\ndef-macro pe_mac_dup\nendmacro\n" },
        { "incomplete macro",            "def-macro pe_mac_incomplete\nnode x y\n" },
        { "duplicate user struct",       "type pe_t1 userstruct:8\ntype pe_t1 userstruct:8\n" },
        { "import with path",            "import ../pe_evil\n" },
        { "import missing module",       "import pe_no_such_module_xyz\n" },
        { "file def-var without =",      "file " + sub + " /def-var:NOEQUALS\n" },
        { "argument type mismatch",      "data pe_s2 = scalar:UINT32,1\ndata pe_i2 = image:U008,16,16\nnode org.khronos.openvx.not pe_s2 pe_i2\n" },
        { "unsupported argument desc",   std::string(ab) + "node org.khronos.openvx.not pe_a nosuch:desc\n" },
        { "graph fails verification",    "data pe_v1 = image:U008,16,16\ndata pe_v2 = image:U016,16,16\nnode org.khronos.openvx.not pe_v1 pe_v2\n" },
    };
    vx_reference refs[2] = { nullptr, nullptr };
    for (auto &c : cases) {
        vx_status s = importIntoNewGraph(ctx, c.second, refs, 2);
        CHECK(s != VX_SUCCESS, "parser error case '%s' unexpectedly imported", c.first);
    }
    remove(sub.c_str());
}

// 5. export with an invalid target file name, and an unknown graph attribute size
void testExportErrors(vx_context ctx)
{
    vx_graph g = vxCreateGraph(ctx);
    CHECK(importText(g, "data ex_a = image:U008,8,8\ndata ex_b = image:U008,8,8\nnode org.khronos.openvx.not ex_a ex_b\n") == VX_SUCCESS,
          "export-error setup import");
    AgoGraphExportInfo info = {};
    strcpy(info.fileName, "/nonexistent_dir/ce_export.gdf");
    CHECK_FAIL(vxSetGraphAttribute(g, VX_GRAPH_ATTRIBUTE_AMD_EXPORT_TO_TEXT, &info, sizeof(info)));
    CHECK_FAIL(vxSetGraphAttribute(g, VX_GRAPH_ATTRIBUTE_AMD_EXPORT_TO_TEXT, &info, sizeof(info) - 1));
    AgoGraphImportInfo imp = {};
    CHECK_FAIL(vxSetGraphAttribute(g, VX_GRAPH_ATTRIBUTE_AMD_IMPORT_FROM_TEXT, &imp, sizeof(imp) - 1));
    vxReleaseGraph(&g);
}

// 6. more descriptions: nested objects, sanity-check failures, numeric/odd threshold formats, tensor parse
//    errors, and virtual objects whose configuration is completed (and re-parsed) at verify time
void testDescriptionsMore(vx_context ctx)
{
    enum { F, O, A };   // must fail to import, must import, either (only exercised)
    struct D { const char *gdf; int expect; bool verify; };
    const D cases[] = {
        { "data x = delay-virtual:2,[image:U008,16,16]\n", A, false },
        { "data x = delay:2,[delay:2,[image:U008,4,4]]\n", F, false },
        { "data x = objectarray:2,[delay:2,[image:U008,4,4]]\n", F, false },
        { "data x = objectarray:2,[objectarray:2,[image:U008,4,4]]\n", F, false },
        { "data x = image-uniform:U008,0,0,7\n", A, false },
        { "data x = image-uniform-virtual:NV12,16,16,1,2,3\n", A, false },
        { "data x = image-uniform-virtual:IYUV,16,16,1,2,3\n", A, false },
        { "data m = scalar:UINT32,1\ndata x = image-roi:m,0,0,4,4\n", F, false },
        { "data x = pyramid:U008,32,32,0,HALF\n", F, false },
        { "data x = pyramid:U008,0,0,3,HALF\n", A, false },
        { "data x = pyramid:U008,32,32,3,3.5\n", A, false },
        { "data x = array:NO_SUCH_STRUCT,10\n", F, false },
        { "data x = array:KEYPOINT,0\n", A, false },
        { "data x = distribution:0,0,256\n", A, false },
        { "data x = distribution:300,0,256\n", A, false },
        { "data x = lut:UINT8,0\n", A, false },
        { "data x = threshold:BINARY,UINT8:I=0x38303055,O=U008\n", A, false },
        { "data x = threshold:BINARY,UINT8:I=U08,O=U008\n", A, false },
        { "data x = threshold:BINARY,UINT32\n", A, false },
        { "data x = threshold:RANGE,INT32\n", A, false },
        { "data x = threshold:BINARY,UINT16\n", A, false },
        { "data x = threshold:BINARY,UINT8:I=RGB2,O=U008\n", A, false },
        { "data x = convolution:4,3\n", A, false },
        { "data x = convolution:0,0\n", A, false },
        { "data x = matrix:FLOAT32,0,0\n", A, false },
        { "data x = remap:0,0,8,8\n", A, false },
        { "data x = tensor:x\n", F, false },
        { "data x = tensor:2,{4,4},\n", F, false },
        { "data x = tensor:2,{4,4},INT16,x\n", A, false },     // accepted: a non-numeric fixed point position is not rejected
        { "data x = tensor:2,{4294967296,4294967296},INT16,0\n", F, false },
        { "data x = tensor:2,{0,4},INT16,0\n", F, false },
        { "data m = scalar:UINT32,1\ndata x = tensor-from-roi:m,2,{0,0},{1,1}\n", F, false },
        { "data m = tensor:2,{8,8},INT16,0\ndata x = tensor-from-roi:m,x\n", F, false },
        { "data m = tensor:2,{8,8},INT16,0\ndata x = tensor-from-roi:m,2,{0,0}\n", F, false },
        { "data m = tensor:2,{8,8},INT16,0\ndata x = tensor-from-roi:m,2,0,0,{1,1}\n", F, false },
        { "data m = tensor:2,{8,8},INT16,0\ndata x = tensor-from-roi:m,2,{0,0},{1}\n", F, false },
        { "data x = ago-canny-stack:0\n", A, false },
        { "data x = ago-scale-matrix:0,0,0,0\n", A, false },
        // virtual objects completed at verify time (multi-plane image, pyramid, object array)
        { "data in = image:RGB2,32,32\ndata v = image-virtual:NV12,0,0\ndata out = image:RGB2,32,32\n"
          "node org.khronos.openvx.color_convert in v\nnode org.khronos.openvx.color_convert v out\n", O, true },
        { "data in = image:RGB2,32,32\ndata v = image-virtual:IYUV,0,0\ndata out = image:RGBX,32,32\n"
          "node org.khronos.openvx.color_convert in v\nnode org.khronos.openvx.color_convert v out\n", O, true },
        { "data in = image:U008,32,32\ndata p = pyramid-virtual:VIRT,0,0,3,HALF\ndata out = image:U008,32,32\n"
          "data p2 = pyramid:U008,32,32,3,HALF\n"
          "node org.khronos.openvx.gaussian_pyramid in p\nnode org.khronos.openvx.gaussian_pyramid in p2\n"
          "node org.khronos.openvx.laplacian_reconstruct p2 in out\n", A, true },
    };
    for (const D &d : cases) {
        vx_graph g = vxCreateGraph(ctx);
        vx_status s = importText(g, d.gdf);
        if (d.expect != A)
            CHECK((s == VX_SUCCESS) == (d.expect == O), "GDF '%s' expected %s, import -> %d", d.gdf, d.expect == O ? "success" : "failure", (int)s);
        if (s == VX_SUCCESS && d.verify) {
            vx_status v = vxVerifyGraph(g);
            if (d.expect == O) CHECK(v == VX_SUCCESS, "GDF '%s': verify -> %d", d.gdf, (int)v);
            if (v == VX_SUCCESS) CHECK_OK(vxProcessGraph(g));
        }
        vxReleaseGraph(&g);
    }
}

} // namespace

void section_gdf_import()
{
    vx_context ctx = ceCreateContext();
    CHECK_REF(ctx);
    if (vxGetStatus((vx_reference)ctx) != VX_SUCCESS) return;
    testControlConstructs(ctx);
    testAppReferences(ctx);
    testDescriptions(ctx);
    testDescriptionsMore(ctx);
    testParserErrors(ctx);
    testExportErrors(ctx);
    vxReleaseContext(&ctx);
}
