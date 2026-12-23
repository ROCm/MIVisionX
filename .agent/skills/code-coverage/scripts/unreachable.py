#!/usr/bin/env python3
"""Summarize coverage against code that cannot run on the HIP build.

usage: unreachable.py coverage.json SRC_ROOT [--uncovered-functions]

coverage.json and coverage.lcov are the llvm-cov exports written by 04_report.sh; coverage.lcov is read from the
same directory and gives the merged per-line counts, so only lines that no record covered are ever excluded.

UNREACHABLE lists functions that no input can reach in a HIP-backend build of libopenvx/libvxu.
In addition, a static function defined in a header gets its own copy (and its own coverage record)
in every translation unit that includes the header; a copy in a TU whose source never mentions the
function can never run. SRC_ROOT (the MIVisionX checkout) is searched for the TU sources to detect those.
An internal function with no caller anywhere in SRC_ROOT (and no kernel-table entry) is excluded too; a function
declared in a public header (any include/ directory) is not, since applications can call it.

Prints raw line/function coverage, then the same numbers with the unreachable code removed from
the denominators, and optionally every uncovered function.
"""
import json, os, re, subprocess, sys

# (regex on the mangled or plain function name, reason)
UNREACHABLE = [
    (r'agoGpuHip(SuperNode(Merge|Update|Wait|Finalize|Launch)|ReleaseSuperNode)', 'HIP backend never creates supernodes (ago_drama_alloc.cpp: "Not supported in HIP for now")'),
    (r'AgoSuperNodeC[12]', 'HIP backend never creates supernodes'),
    (r'agoGpuOcl', 'OpenCL backend code in a HIP build'),
    (r'(upsampleImage|replicateConvolve|auxReadRect)', 'legacy Laplacian upsample: the only caller passes Gaussian 5x5/scale 256/replicate, which always takes the fast path'),
    (r'vx_uint8_compare', 'no caller'),
    (r'ovxKernel_Invalid', 'no caller'),
    (r'(agoKernel_|HafCpu_)FastCornerMerge_XY_XY', 'internal kernel whose validator rejects every argument list (parameter 1 is a scalar, validated as a keypoint array); the optimizer never creates it'),
    (r'(agoKernel_|HafCpu_)HistogramMerge_DATA_DATA', 'internal kernel whose validator accepts only 33-bin distributions while the merge assumes 256 bins; the optimizer never creates it'),
]

# switch statements whose case labels are limited by an earlier check in the same function:
# (file name, function definition regex, switch regex, reachable case labels, reason)
DEAD_CASES = [
    ('vx_api.cpp', r'vxCreateVirtualThresholdForImage\s*\(', r'switch\s*\(\s*output_format\s*\)', {'VX_DF_IMAGE_U8', 'VX_DF_IMAGE_U1'},
     'switch cases excluded by the format check at the top of vxCreateVirtualThresholdForImage (output must be U8 or U1)'),
]


def block_end(lines, i):
    """index of the line holding the brace that closes the first '{' at or after line i (0-based)"""
    depth, seen = 0, False
    for k in range(i, len(lines)):
        code = re.sub(r'//.*$', '', lines[k])
        for ch in code:
            if ch == '{':
                depth += 1; seen = True
            elif ch == '}':
                depth -= 1
                if seen and depth == 0:
                    return k
    return None


def source_dead_ranges(path, lines):
    """(first, last, reason) 1-based line ranges that cannot execute, found from the source text"""
    out = []
    base = os.path.basename(path)
    # "bool bBoder = 1; ... if (bBoder) { ... } else { dead }"
    for i, t in enumerate(lines):
        if re.match(r'\s*bool\s+bBoder\s*=\s*1\s*;', t):
            for k in range(i + 1, min(i + 100, len(lines))):
                if re.search(r'if\s*\(\s*bBoder\s*\)', lines[k]):
                    e = block_end(lines, k)
                    if e is None:
                        break
                    # "} else {" on the closing line, or "else" on the next non-blank line
                    rest = lines[e][lines[e].rfind('}') + 1:]
                    el = e if re.match(r'\s*else\b', rest) else next((m for m in range(e + 1, len(lines)) if lines[m].strip()), None)
                    if el is not None and (el == e or re.match(r'\s*else\b', lines[el])):
                        ee = block_end(lines, el)
                        if ee is not None:
                            out.append((el + 2, ee + 1, '"else" branch of "if (bBoder)" after "bool bBoder = 1;"'))
                    break
    for fname, fre, sre, live, why in DEAD_CASES:
        if base != fname:
            continue
        for i, t in enumerate(lines):
            if re.search(fre, t) and not t.rstrip().endswith(';'):
                for k in range(i, min(i + 200, len(lines))):
                    if re.search(sre, lines[k]):
                        e = block_end(lines, k)
                        labels, start = [], None
                        for m in range(k + 1, e or k + 1):
                            lab = re.match(r'\s*(case\s+(\w+)\s*:|default\s*:)', lines[m])
                            if lab:
                                if start is not None and any_code:
                                    if not (set(labels) & live):
                                        out.append((start + 1, m, why))
                                    labels, start = [], None
                                if start is None:
                                    start, any_code = m, False
                                labels.append(lab.group(2) or 'default')
                            elif lines[m].strip() and start is not None:
                                any_code = True
                        if start is not None and not (set(labels) & live):
                            out.append((start + 1, e, why))
                        break
                break
    return out


def uncovered_lines(lcov_path):
    """{(file, line)} of executable lines with count 0 after merging every function record (template instances,
    per-TU copies of static header functions), read from llvm-cov's lcov export (DA:<line>,<count> per source file).
    Also returns the (executable, covered) totals, which must equal llvm-cov's line totals."""
    out, n_exec, n_cov, name = set(), 0, 0, None
    for t in open(lcov_path, errors='replace'):
        if t.startswith('SF:'):
            name = t[3:].rstrip('\n')
        elif t.startswith('DA:'):
            line, count = t[3:].split(',')[:2]
            n_exec += 1
            if int(count) > 0:
                n_cov += 1
            else:
                out.add((name, int(line)))
    return out, n_exec, n_cov


def demangle(names):
    try:
        out = subprocess.run(['c++filt'], input='\n'.join(names), capture_output=True, text=True).stdout.split('\n')
        return dict(zip(names, out))
    except OSError:
        return {n: n for n in names}


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    d = json.load(open(sys.argv[1]))['data'][0]
    src_root = sys.argv[2]
    # a wrong root (e.g. an unset shell variable giving "/amd_openvx") silently classifies every function as
    # "never referenced", so refuse to run without the sources
    if not any(f.endswith('.cpp') for _, _, files in os.walk(src_root) for f in files):
        print(f"ERROR: no .cpp sources under SRC_ROOT '{src_root}' - pass the MIVisionX checkout (or its amd_openvx dir)")
        return 2
    tot = d['totals']
    lines_cov, lines_cnt = tot['lines']['covered'], tot['lines']['count']
    fn_cov, fn_cnt = tot['functions']['covered'], tot['functions']['count']
    # Only lines that are uncovered after merging all records may leave the denominator: a line missed by one copy of a
    # header function (or by one region) can be covered by another, and excluding it would inflate the percentage.
    lcov = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), 'coverage.lcov')
    if not os.path.isfile(lcov):
        print(f"ERROR: {lcov} not found (04_report.sh writes it next to coverage.json)")
        return 2
    uncovered_set, n_exec, n_cov = uncovered_lines(lcov)
    # llvm-cov's summary totals and its per-line (lcov) view differ by a few dozen lines (macro expansions, header
    # lines); a large difference means the two files do not come from the same profile
    if abs(n_exec - lines_cnt) > 0.01 * lines_cnt or abs(n_cov - lines_cov) > 0.01 * lines_cnt:
        print(f"ERROR: {lcov} has {n_cov}/{n_exec} lines covered but coverage.json {lines_cov}/{lines_cnt}; "
              "export both from the same profile")
        return 2

    tu_paths = {}
    for root, _, files in os.walk(src_root):
        for f in files:
            if f.endswith(('.cpp', '.c')):
                tu_paths.setdefault(f, os.path.join(root, f))
    tu_text = {}

    def tu_mentions(tu, plain):
        if tu not in tu_paths:
            return True
        if tu not in tu_text:
            tu_text[tu] = open(tu_paths[tu], errors='replace').read()
        return re.search(r'\b' + re.escape(plain) + r'\s*\(', tu_text[tu]) is not None

    # all library sources (.cpp and .h), for the "never referenced" check
    all_text = []
    public_text = []    # installed headers (amd_openvx/openvx/include/...): what applications can call
    for root, _, files in os.walk(src_root):
        public = 'include' in os.path.relpath(root, src_root).split(os.sep)
        for f in files:
            if f.endswith(('.cpp', '.c', '.h', '.hpp')):
                text = open(os.path.join(root, f), errors='replace').read()
                all_text.append(text)
                if public:
                    public_text.append(text)
    ref_cache = {}

    def is_public(plain):
        # an API declared in a public header stays callable by applications even with no caller in the tree
        pat = re.compile(r'\b' + re.escape(plain) + r'\s*\(')
        return any(pat.search(t) for t in public_text)

    def is_referenced(plain):
        # a use is any mention that is not the definition or a declaration: definitions/declarations start a line
        # with a return type followed by the name; every other mention (call, address-of, table entry) counts
        if plain in ref_cache:
            return ref_cache[plain]
        pat_any = re.compile(r'\b' + re.escape(plain) + r'\b')
        pat_decl = re.compile(r'^[ \t]*(?:static\s+|inline\s+|extern\s+)*[A-Za-z_][\w:<>\*\s&]*?[\s\*&]' + re.escape(plain) + r'\s*$'
                              r'|^[ \t]*(?:static\s+|inline\s+|extern\s+)*[A-Za-z_][\w:<>\*\s&]*?[\s\*&]' + re.escape(plain) + r'\s*\(', re.M)
        uses = sum(len(pat_any.findall(t)) - len(pat_decl.findall(t)) for t in all_text)
        # kernel tables build agoKernel_<X>/ovxKernel_<X> by token pasting: AGO_KERNEL_ENTRY(id, ..., X, ...)
        m = re.match(r'(agoKernel_|ovxKernel_)(\w+)$', plain)
        if m and uses <= 0:
            pasted = re.compile(r'KERNEL_ENTRY\w*\s*\([^)]*\b' + re.escape(m.group(2)) + r'\b')
            uses = sum(len(pasted.findall(t)) for t in all_text)
        ref_cache[plain] = uses > 0
        return uses > 0

    funcs = d['functions']
    dem = demangle(sorted({f['name'].split(':', 1)[-1] for f in funcs}))

    excl_fns = 0
    per_reason = {}
    excl_line_keys = set()
    uncovered = []
    # line -> covered? for each file, from all functions (a line is covered if any region covering it ran)
    seen = set()
    for f in funcs:
        name = f['name']
        file0 = f['filenames'][0]
        # the same function is listed once per object (libopenvx, libvxu); llvm-cov totals count it once
        if (file0, name) in seen:
            continue
        seen.add((file0, name))
        tu, _, mangled = name.rpartition(':') if ':' in name and name.split(':', 1)[0].endswith(('.cpp', '.c', '.h')) else ('', '', name)
        plain = dem.get(mangled, mangled)
        plain_short = re.sub(r'\(.*$', '', plain).split('::')[-1]
        missed = set()
        for r in f['regions']:
            if r[7] == 0 and r[5] == 0 and r[4] == 0:
                for l in range(r[0], r[2] + 1):
                    missed.add((file0, l))
        missed &= uncovered_set
        reason = None
        for pat, why in UNREACHABLE:
            if re.search(pat, name) or re.search(pat, plain):
                reason = why
                break
        if reason is None and f['count'] == 0 and file0.endswith('.h') and tu and not tu_mentions(tu, plain_short):
            reason = 'static header function copy in a translation unit that never calls it'
        if reason is None and f['count'] == 0 and plain_short and not is_referenced(plain_short) and not is_public(plain_short):
            reason = 'never referenced (internal: no call, not in a kernel table, not declared in a public header)'
        if f['count'] == 0:
            uncovered.append((len(missed), (tu + ':' if tu else '') + plain[:90], os.path.basename(file0), reason or ''))
        if reason:
            pr = per_reason.setdefault(reason, [set(), 0])
            if f['count'] == 0:
                excl_fns += 1
                pr[1] += 1
            pr[0] |= missed
            excl_line_keys |= missed

    # code after "#if USE_AVX { ... return X; } #endif": with USE_AVX=1 (ago_internal.h default) the AVX block
    # always returns, so the legacy SSE implementation that follows it in the same function never runs
    avx_dead = set()
    src_cache = {}
    func_extent = {}
    for f in funcs:
        file0 = f['filenames'][0]
        ls = [r[0] for r in f['regions'] if r[7] == 0 and r[5] == 0] + [r[2] for r in f['regions'] if r[7] == 0 and r[5] == 0]
        if ls:
            func_extent.setdefault(file0, []).append((min(ls), max(ls)))
    for file0, extents in func_extent.items():
        base = os.path.basename(file0)
        path = tu_paths.get(base)
        if not path or not base.startswith('ago_haf_cpu'):
            continue
        lines = src_cache.setdefault(path, open(path, errors='replace').read().split('\n'))
        stack = []
        for i, text in enumerate(lines, start=1):
            t = text.strip()
            if t.startswith('#if'):
                stack.append([i, t, None])
            elif t.startswith('#else') or t.startswith('#elif'):
                if stack and stack[-1][2] is None:
                    stack[-1][2] = i
            elif t.startswith('#endif') and stack:
                start, cond, else_line = stack.pop()
                if cond.replace(' ', '') not in ('#ifUSE_AVX', '#if(USE_AVX)'):
                    continue
                # the compiled (USE_AVX=1) part ends at the #else when there is one; the #else part is not compiled
                end = else_line or i
                # last statements of the AVX part: "return ...;" optionally followed by closing braces
                j = end - 2
                while j >= 0 and lines[j].strip() in ('', '}'):
                    j -= 1
                if j < start or not re.match(r'return\b.*;\s*$', lines[j].strip()):
                    continue
                # the return must be unconditional: at brace depth 0 of the #if region, or at depth 1 when the
                # region is one bare "{ ... }" block (a return inside an if/for/while does not end the function)
                depth, first_code, ret_depth = 0, None, None
                for k in range(start, end - 1):        # lines[start] is the line after "#if USE_AVX"
                    code = re.sub(r'//.*$', '', lines[k]).strip()
                    if not code:
                        continue
                    if first_code is None:
                        first_code = code
                    if k == j:
                        ret_depth = depth
                    depth += code.count('{') - code.count('}')
                bare_block = first_code == '{'
                if ret_depth is None or depth != 0 or not (ret_depth == 0 or (bare_block and ret_depth == 1)):
                    continue
                # the enclosing function: the extent that contains the whole #if ... #endif
                for (a, b) in extents:
                    if a < start and i < b:
                        for l in range(i + 1, b + 1):
                            avx_dead.add((file0, l))
                        break
    # only lines that are uncovered after merging count (covered lines in a range would mean the analysis is wrong)
    all_missed = uncovered_set
    avx_missed = (avx_dead & all_missed) - excl_line_keys
    if avx_missed:
        per_reason['legacy SSE code after an unconditional return in the "#if USE_AVX" block (USE_AVX=1)'] = [avx_missed, 0]
        excl_line_keys |= avx_missed

    # constant conditions / impossible switch cases found in the source text
    for file0 in sorted({f['filenames'][0] for f in funcs}):
        path = tu_paths.get(os.path.basename(file0))
        if not path:
            continue
        lines = src_cache.setdefault(path, open(path, errors='replace').read().split('\n'))
        for first, last, why in source_dead_ranges(path, lines):
            dead = {(file0, l) for l in range(first, last + 1)} & all_missed
            dead -= excl_line_keys
            if dead:
                per_reason.setdefault(why, [set(), 0])[0].update(dead)
                excl_line_keys |= dead

    # a missed line is only removed from the denominator once
    excl_lines = len(excl_line_keys)
    # function counts from the de-duplicated records (llvm-cov's own function totals merge records differently)
    fn_cnt = len(seen)
    fn_cov = fn_cnt - len(uncovered)
    print(f"raw       lines {lines_cov}/{lines_cnt} = {100.0 * lines_cov / lines_cnt:.2f}%   functions {fn_cov}/{fn_cnt} = {100.0 * fn_cov / fn_cnt:.2f}%"
          f"   (llvm-cov report: {tot['functions']['covered']}/{tot['functions']['count']})")
    print(f"per-line   lines {n_cov}/{n_exec} in coverage.lcov (the exclusions below are lines uncovered there)")
    al, af = lines_cnt - excl_lines, fn_cnt - excl_fns
    print(f"reachable lines {lines_cov}/{al} = {100.0 * lines_cov / al:.2f}%   functions {fn_cov}/{af} = {100.0 * fn_cov / af:.2f}%"
          f"   (excluded {excl_lines} lines, {excl_fns} functions)")
    for why, (ls, n) in sorted(per_reason.items(), key=lambda x: -len(x[1][0])):
        print(f"  {len(ls):5d} lines {n:3d} fns  {why}")
    print(f"90% of all lines needs {max(0, int(0.9 * lines_cnt + 0.9999) - lines_cov)} more covered lines; "
          f"90% of reachable lines needs {max(0, int(0.9 * al + 0.9999) - lines_cov)}")
    if '--uncovered-functions' in sys.argv:
        print("\nuncovered functions (lines, name, file, unreachable reason):")
        for n, name, fn, why in sorted(uncovered, key=lambda x: (x[3] != '', -x[0])):
            print(f"  {n:4d}  {name}  [{fn}]  {why}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
