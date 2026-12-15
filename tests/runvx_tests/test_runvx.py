#!/usr/bin/env python3
"""
CTest / CI helper: regression tests for RunVX tensor handling and timing output.

Each case writes a small GDF and its reference files into a temporary directory,
runs runvx on it and checks the exit status and the printed result. The cases
guard these fixes (issue #1935):

* tensor ``init @fill~u8~`` / ``~i16~`` / ``~i32~`` / ``~f32~`` copies the
  filled values into the tensor (it used to be ignored);
* exact ``compare`` of types other than INT16 / FLOAT16 / FLOAT32 uses memcmp
  (memcpy made every compare a mismatch);
* 5-D and 6-D tensors are created, initialized and compared in full; 7-D is
  rejected while the GDF is parsed instead of overflowing the dimension arrays;
* ``init`` of a tensor view (tensor-from-roi), including a view that starts
  inside dimension 0;
* FLOAT16 compare converts halves exactly: +0 == -0, infinities and NaNs;
* ``maxerr=`` and ``avgerr=`` (mean squared difference) can be combined, in
  either order;
* ``-warmup:<n>`` statistics (count, median, nearest-rank p95 / p99) and the
  3-decimal verbose per-frame time.

Only the CPU target is used (AGO_DEFAULT_TARGET=CPU): the tensor code under test
is host-side RunVX code, and the copies run through vxCopyTensorPatch on the host.

usage: test_runvx.py --runvx <path to runvx>
"""

import argparse
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

DUMMY_GRAPH = (
    "data img_in  = image:16,16,U008\n"
    "data img_out = image:16,16,U008\n"
    "node org.khronos.openvx.not img_in img_out\n"
)


def pack(fmt, values):
    return struct.pack("<%d%s" % (len(values), fmt), *values)


class Case:
    """One runvx run: a GDF body, reference files, extra runvx arguments and a check."""

    def __init__(self, name, gdf, files=None, args=None, check=None):
        self.name = name
        self.gdf = gdf
        self.files = files or {}
        self.args = args or []
        self.check = check


# ---------------------------------------------------------------- checks
def expect_match(out, rc):
    if rc != 0:
        return f"runvx exited {rc}, expected a match"
    if "COMPARE MISMATCHED" in out:
        return "compare reported a mismatch"
    if "COMPARE MATCHED" not in out:
        return "no 'COMPARE MATCHED' line"
    return None


def expect_mismatch(max_err=None):
    def check(out, rc):
        if rc == 0:
            return "runvx exited 0, expected a compare failure"
        m = re.search(r"COMPARE MISMATCHED(?: \[max-err: ([^\]]+)\])?", out)
        if not m:
            return "no 'COMPARE MISMATCHED' line"
        if max_err is not None and (m.group(1) or "").strip() != max_err:
            return f"max-err {m.group(1)!r}, expected {max_err!r}"
        return None
    return check


def expect_error(pattern):
    def check(out, rc):
        if rc == 0:
            return "runvx exited 0, expected an error"
        if not re.search(pattern, out):
            return f"output does not match {pattern!r}"
        return None
    return check


def tensor_case(name, decl, init, ref_name, ref_bytes, compare_opts, check):
    gdf = (DUMMY_GRAPH + f"data t = {decl}\n" + f"init t {init}\n" +
           f"compare t ~/{ref_name}{(' ' + compare_opts) if compare_opts else ''}\n")
    return Case(name, gdf, {ref_name: ref_bytes}, ["-v"], check)


# ---------------------------------------------------------------- cases
def fill_cases():
    cases = []
    # @fill of every element type, exact compare against the filled value
    cases.append(tensor_case("fill-u8", "tensor:2,{8,4},UINT8,0", "@fill~u8~7",
                             "u8_7.bin", pack("B", [7] * 32), "", expect_match))
    cases.append(tensor_case("fill-i16", "tensor:2,{4,2},INT16,0", "@fill~i16~-3",
                             "i16_m3.bin", pack("h", [-3] * 8), "", expect_match))
    cases.append(tensor_case("fill-i32", "tensor:2,{4,2},INT32,0", "@fill~i32~100000",
                             "i32.bin", pack("i", [100000] * 8), "", expect_match))
    cases.append(tensor_case("fill-f32", "tensor:2,{4,2},FLOAT32,0", "@fill~f32~1.5",
                             "f32.bin", pack("f", [1.5] * 8), "", expect_match))
    # exact compare (memcmp) must detect one differing byte, in the last element
    cases.append(tensor_case("exact-u8-last-byte", "tensor:2,{8,4},UINT8,0", "@fill~u8~7",
                             "u8_last.bin", pack("B", [7] * 31 + [8]), "", expect_mismatch()))
    cases.append(tensor_case("exact-i32-first", "tensor:2,{4,2},INT32,0", "@fill~i32~5",
                             "i32_first.bin", pack("i", [6] + [5] * 7), "", expect_mismatch()))
    return cases


def rank_cases():
    cases = []
    for n in (5, 6):
        dims = "{" + ",".join(["2"] * n) + "}"
        count = 2 ** n
        cases.append(tensor_case(f"{n}d-i16-match", f"tensor:{n},{dims},INT16,0", "@fill~i16~10",
                                 f"i16_{n}d.bin", pack("h", [10] * count), "", expect_match))
        cases.append(tensor_case(f"{n}d-i16-last", f"tensor:{n},{dims},INT16,0", "@fill~i16~10",
                                 f"i16_{n}d_last.bin", pack("h", [10] * (count - 1) + [11]), "",
                                 expect_mismatch("1")))
        cases.append(tensor_case(f"{n}d-u8-last", f"tensor:{n},{dims},UINT8,0", "@fill~u8~3",
                                 f"u8_{n}d_last.bin", pack("B", [3] * (count - 1) + [4]), "",
                                 expect_mismatch()))
        cases.append(tensor_case(f"{n}d-f32-last", f"tensor:{n},{dims},FLOAT32,0", "@fill~f32~2",
                                 f"f32_{n}d_last.bin", pack("f", [2.0] * (count - 1) + [2.5]), "",
                                 expect_mismatch("0.500000")))
        # a file init of a 5-D / 6-D tensor round-trips element by element
        values = list(range(count))
        cases.append(Case(f"{n}d-file-init", DUMMY_GRAPH +
                          f"data t = tensor:{n},{dims},INT16,0\ninit t ~/ramp_{n}d.bin\ncompare t ~/ramp_{n}d.bin\n",
                          {f"ramp_{n}d.bin": pack("h", values)}, ["-v"], expect_match))
    # more dimensions than AGO supports: rejected while parsing, for each tensor syntax
    seven = "{2,2,2,2,2,2,2}"
    cases.append(Case("7d-tensor", DUMMY_GRAPH + f"data t = tensor:7,{seven},INT16,0\n",
                      check=expect_error(r"num-of-dims 7 is out of range \[1\.\.6\]")))
    cases.append(Case("7d-virtual", DUMMY_GRAPH + f"data t = virtual-tensor:7,{seven},INT16,0\n",
                      check=expect_error(r"num-of-dims 7 is out of range \[1\.\.6\]")))
    cases.append(Case("7d-roi", DUMMY_GRAPH + "data m = tensor:2,{2,2},INT16,0\n" +
                      "data v = tensor-from-roi:m,7,{0,0,0,0,0,0,0},{1,1,1,1,1,1,1}\n",
                      check=expect_error(r"num-of-dims 7 is out of range \[1\.\.6\]")))
    cases.append(Case("0d-tensor", DUMMY_GRAPH + "data t = tensor:0,{2},INT16,0\n",
                      check=expect_error(r"num-of-dims 0 is out of range \[1\.\.6\]")))
    return cases


def view_cases():
    """init of a tensor-from-roi view writes exactly the view's elements of the master."""
    cases = []
    for n, vstart in ((5, 0), (5, 1), (6, 1)):
        mdims = [4] + [2] * (n - 1)
        start = [vstart] + [0] * (n - 1)
        end = [vstart + 2] + mdims[1:]
        ref = []
        for i in range(math.prod(mdims)):
            d0 = i % mdims[0]
            ref.append(7 if start[0] <= d0 < end[0] else 0)
        lst = lambda v: "{" + ",".join(str(x) for x in v) + "}"
        gdf = (DUMMY_GRAPH +
               f"data master = tensor:{n},{lst(mdims)},INT16,0\n" +
               f"data view = tensor-from-roi:master,{n},{lst(start)},{lst(end)}\n" +
               "init master @fill~i16~0\n" +
               "init view @fill~i16~7\n" +
               f"compare master ~/view_{n}d_{vstart}.bin\n")
        cases.append(Case(f"view-{n}d-start{vstart}", gdf,
                          {f"view_{n}d_{vstart}.bin": pack("h", ref)}, ["-v"], expect_match))
    return cases


def half_cases():
    cases = []
    # +0, +inf, smallest subnormal, 1.0, NaN
    base = [0x0000, 0x7C00, 0x0001, 0x3C00, 0x7E00]

    def case(name, ref, opts, check):
        gdf = (DUMMY_GRAPH + "data t = tensor:1,{5},FLOAT16,0\ninit t ~/h_base.bin\n" +
               f"compare t ~/h_{name}.bin{(' ' + opts) if opts else ''}\n")
        cases.append(Case(f"f16-{name}", gdf, {"h_base.bin": pack("H", base), f"h_{name}.bin": pack("H", ref)},
                          ["-v"], check))

    case("same", base, "", expect_match)
    case("neg-zero", [0x8000] + base[1:], "", expect_match)                    # -0 == +0
    case("other-nan", base[:4] + [0x7E01], "", expect_match)                    # NaN payloads: both NaN
    case("inf-vs-max", [0x0000, 0x7BFF] + base[2:], "maxerr=100", expect_mismatch("inf"))  # +inf vs 65504
    case("inf-vs-neg-inf", [0x0000, 0xFC00] + base[2:], "maxerr=1e30", expect_mismatch("inf"))
    case("nan-vs-one", base[:4] + [0x3C00], "maxerr=1e30", expect_mismatch("inf"))
    case("subnormal-exact", [0x0000, 0x7C00, 0x0000, 0x3C00, 0x7E00], "", expect_mismatch())
    case("subnormal-tol", [0x0000, 0x7C00, 0x0000, 0x3C00, 0x7E00], "maxerr=1e-7", expect_match)  # 2^-24
    # FLOAT32 uses the same comparison
    f_base = [0.0, float("inf"), float("nan"), 1.0]
    for name, ref, opts, check in (
            ("f32-specials", [-0.0, float("inf"), float("nan"), 1.0], "", expect_match),
            ("f32-nan-vs-one", [0.0, float("inf"), 1.0, 1.0], "maxerr=1e30", expect_mismatch("inf")),
            ("f32-tol", [0.0, float("inf"), float("nan"), 1.5], "maxerr=0.5", expect_match)):
        gdf = (DUMMY_GRAPH + "data t = tensor:1,{4},FLOAT32,0\ninit t ~/f_base.bin\n" +
               f"compare t ~/{name}.bin{(' ' + opts) if opts else ''}\n")
        cases.append(Case(name, gdf, {"f_base.bin": pack("f", f_base), f"{name}.bin": pack("f", ref)},
                          ["-v"], check))
    return cases


def limit_cases():
    """INT16 @fill 10 against 12 everywhere: max error 2, mean squared error 4."""
    cases = []
    ref = pack("h", [12] * 8)
    for opts, check in (
            ("", expect_mismatch("2")),                       # exact
            ("maxerr=1 avgerr=10", expect_mismatch("2")),      # max limit violated
            ("avgerr=10 maxerr=1", expect_mismatch("2")),      # same, other order
            ("maxerr=2 avgerr=10", expect_match),
            ("avgerr=10 maxerr=2", expect_match),
            ("maxerr=2 avgerr=3", expect_mismatch("2")),       # mean squared limit violated
            ("maxerr=2", expect_match),                       # avgerr unlimited
            ("avgerr=4", expect_match),                       # maxerr unlimited
            ("avgerr=3", expect_mismatch("2"))):
        name = "limits-" + (opts.replace(" ", "-").replace("=", "") or "exact")
        cases.append(tensor_case(name, "tensor:2,{4,2},INT16,0", "@fill~i16~10", "i16_12.bin", ref, opts, check))
    return cases


# ---------------------------------------------------------------- timing
FRAME_RE = re.compile(r"^csv,FRAME  ,  PASS,\s*(\d+),\s*(-?\d+\.\d{3}),", re.M)
WARMUP_RE = re.compile(r"^> graph time after (\d+) warm-up frame\(s\): count (\d+), mean (\S+), min (\S+), "
                       r"median (\S+), p95 (\S+), p99 (\S+), max (\S+) ms$", re.M)
OVERALL_RE = re.compile(r"^csv,OVERALL,.*\(median (\S+)\)$", re.M)


def nearest_rank(sorted_values, p):
    rank = math.ceil(p * len(sorted_values) / 100)
    return sorted_values[max(rank, 1) - 1]


def check_warmup(frames, warmup):
    def check(out, rc):
        if rc != 0:
            return f"runvx exited {rc}"
        times = [float(t) for _, t in FRAME_RE.findall(out)]
        if len(times) != frames:
            return f"{len(times)} verbose per-frame lines with a 3-decimal time, expected {frames}"
        m = WARMUP_RE.search(out)
        if not m:
            return "no '> graph time after ... warm-up frame(s)' line"
        got_warmup, count, mean, tmin, median, p95, p99, tmax = m.groups()
        if int(got_warmup) != warmup or int(count) != frames - warmup:
            return f"warm-up {got_warmup} / count {count}, expected {warmup} / {frames - warmup}"
        # the statistics are over the frames after the warm-up, recomputed here from the
        # per-frame times (both printed with 3 decimals, so allow one rounding step)
        t = sorted(times[warmup:])
        n = len(t)
        expect = {
            "mean": sum(t) / n, "min": t[0], "max": t[-1],
            "median": (t[(n - 1) // 2] + t[n // 2]) / 2,
            "p95": nearest_rank(t, 95), "p99": nearest_rank(t, 99),
        }
        got = {"mean": mean, "min": tmin, "max": tmax, "median": median, "p95": p95, "p99": p99}
        for key, value in expect.items():
            if abs(float(got[key]) - value) > 0.0015:
                return f"{key} {got[key]}, expected {value:.3f} from the per-frame times {t}"
        if not (float(tmin) <= float(median) <= float(p95) <= float(p99) <= float(tmax)):
            return "statistics are not ordered min <= median <= p95 <= p99 <= max"
        if warmup == 0:
            o = OVERALL_RE.search(out)
            if not o or o.group(1) != median:
                return f"-warmup:0 median {median} differs from the csv,OVERALL median {o and o.group(1)}"
        return None
    return check


def timing_cases():
    plain = DUMMY_GRAPH
    cases = [
        Case("warmup-20-5", plain, args=["-v", "-frames:20", "-warmup:5"], check=check_warmup(20, 5)),
        Case("warmup-6-0", plain, args=["-v", "-frames:6", "-warmup:0"], check=check_warmup(6, 0)),
        Case("warmup-101-1", plain, args=["-v", "-frames:101", "-warmup:1"], check=check_warmup(101, 1)),
        Case("warmup-leading-zero", plain, args=["-v", "-frames:8", "-warmup:03"], check=check_warmup(8, 3)),
    ]

    def none_measured(out, rc):
        if rc != 0:
            return f"runvx exited {rc}"
        if "> graph time after 10 warm-up frame(s): no frames measured" not in out:
            return "missing 'no frames measured' line"
        return None

    def no_warmup(out, rc):
        if rc != 0:
            return f"runvx exited {rc}"
        if "warm-up" in out:
            return "warm-up statistics printed without -warmup"
        return None

    cases.append(Case("warmup-all", plain, args=["-frames:5", "-warmup:10"], check=none_measured))
    cases.append(Case("warmup-off", plain, args=["-frames:3"], check=no_warmup))
    # the value must be a whole non-negative integer: no suffix, fraction, sign or overflow
    for i, bad in enumerate(("x", "", "5oops", "5.5", "-1", "+3", " 3", "3 ", "99999999999")):
        cases.append(Case(f"warmup-invalid-{i}", plain, args=["-frames:3", f"-warmup:{bad}"],
                          check=expect_error(r"invalid -warmup option")))
    return cases


# ---------------------------------------------------------------- driver
def run_case(runvx, work, case):
    d = work / case.name
    d.mkdir()
    for name, data in case.files.items():
        (d / name).write_bytes(data)
    gdf = d / "test.gdf"
    gdf.write_text(case.gdf)
    env = os.environ.copy()
    env["AGO_DEFAULT_TARGET"] = "CPU"
    cmd = [str(runvx)] + case.args + [f"-root:{d}", "file", str(gdf)]
    try:
        result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace", timeout=300)
    except subprocess.TimeoutExpired:
        return "timed out", ""
    except OSError as e:  # not executable, wrong format, ...: report as a failure, not a traceback
        return f"cannot run {runvx}: {e}", ""
    return case.check(result.stdout, result.returncode), result.stdout


def main():
    parser = argparse.ArgumentParser(description="RunVX tensor and timing regression tests")
    parser.add_argument("--runvx", required=True, help="path to the runvx executable")
    parser.add_argument("--filter", default="", help="run only the cases whose name contains this text")
    args = parser.parse_args()

    # Use an absolute path: a bare name such as "runvx" would make subprocess search PATH and could
    # run a different runvx than the one checked here.
    runvx = Path(args.runvx).resolve()
    if not runvx.is_file() or not os.access(runvx, os.X_OK):
        print(f"ERROR: runvx is not an executable file: {args.runvx} ({runvx})", file=sys.stderr)
        return 1

    cases = fill_cases() + rank_cases() + view_cases() + half_cases() + limit_cases() + timing_cases()
    cases = [c for c in cases if args.filter in c.name]
    if not cases:
        print(f"ERROR: no test case matches --filter {args.filter!r}", file=sys.stderr)
        return 1
    print(f"runvx: {runvx}", flush=True)
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for case in cases:
            error, out = run_case(runvx, work, case)
            if error:
                failures += 1
                print(f"FAIL [{case.name}]: {error}")
                print("  " + "\n  ".join(out.strip().splitlines()[-15:]))
            else:
                print(f"PASS [{case.name}]")

    print(f"\n{len(cases) - failures} of {len(cases)} runvx tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
