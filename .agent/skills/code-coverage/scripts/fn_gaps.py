#!/usr/bin/env python3
"""Per-function missed lines from an llvm-cov export JSON (de-duplicated across objects).
usage: fn_gaps.py coverage.json [N] [regex-filter] [full]
A line counts as missed when it lies in a zero-count code region and no positive-count region starts on it.
"""
import json, re, subprocess, sys

d = json.load(open(sys.argv[1]))['data'][0]
top = int(sys.argv[2]) if len(sys.argv) > 2 else 80
flt = re.compile(sys.argv[3]) if len(sys.argv) > 3 else None
full = len(sys.argv) > 4 and sys.argv[4] == "full"
seen, rows = set(), []
for f in d['functions']:
    key = (f['filenames'][0], f['name'])
    if key in seen:
        continue
    seen.add(key)
    zero, pos = set(), set()
    for r in f['regions']:
        if r[7] != 0 or r[5] != 0:   # code regions of the function's own file only (not macro expansions)
            continue
        if r[4] == 0:
            zero.update(range(r[0], r[2] + 1))
        else:
            pos.add(r[0])
    missed = sorted(zero - pos)
    if missed:
        rows.append((len(missed), f['filenames'][0].split('MIVisionX/')[-1], f['name'], missed, f['count']))
names = [r[2].split(':', 1)[-1] for r in rows]
try:
    dem = subprocess.run(['c++filt'], input='\n'.join(names), capture_output=True, text=True).stdout.split('\n')
except OSError:   # no c++filt: keep the mangled names
    dem = []
rows = [(n, fn, (dem[i] if i < len(dem) else '') or r, m, c) for i, (n, fn, r, m, c) in enumerate(rows)]
if flt:
    rows = [r for r in rows if flt.search(r[1]) or flt.search(r[2])]
rows.sort(key=lambda x: -x[0])


def ranges(ls):
    out, s, p = [], ls[0], ls[0]
    for l in ls[1:]:
        if l != p + 1:
            out.append(f"{s}-{p}" if s != p else f"{s}")
            s = l
        p = l
    out.append(f"{s}-{p}" if s != p else f"{s}")
    return ','.join(out)


print(f"total missed (approx) {sum(r[0] for r in rows)} in {len(rows)} functions")
for n, fn, name, m, c in rows[:top]:
    # no backslashes inside f-string expressions: that is a SyntaxError before Python 3.12
    short = re.sub(r'\(.*', '', name)[:70]
    base = fn.split('/')[-1]
    called = 'CALLED' if c else 'never '
    rng = ranges(m) if full else ranges(m)[:150]
    print(f"{n:5d} {called} {base}  {short}  {rng}")
