#!/bin/bash
# Step 2: run the full CTS. CPU target = one process. GPU target = one process PER SUITE (isolates GPU faults).
set -uo pipefail
source "$(dirname "$0")/env.sh"
cd "$CTS_SRC/build"
rm -rf "$PROFRAW/CPU" "$PROFRAW/GPU" "$LOGS/gpu_suites"
mkdir -p "$PROFRAW/CPU" "$PROFRAW/GPU" "$LOGS/gpu_suites"

./bin/vx_test_conformance --list_tests 2>&1 | grep -oE '^[A-Za-z0-9_]+\.' | sort -u | tr -d '.' > "$LOGS/suites.txt"
echo "suites: $(wc -l < "$LOGS/suites.txt")"
cat "$CTS_SRC/.cts_source" 2>/dev/null
if grep -qx ReqTags "$LOGS/suites.txt"; then echo "ReqTags suite present. GitLab baseline expects 72 suites, 17420 tests, 7644 enabled."
else echo "NOTE: no ReqTags suite (public GitHub CTS) - totals will be lower than the documented baseline."; fi

echo "== CPU target (full run)"
AGO_DEFAULT_TARGET=CPU LLVM_PROFILE_FILE="$PROFRAW/CPU/full_%p.profraw" \
  ./bin/vx_test_conformance --show_test_duration=1 > "$LOGS/full_CPU.log" 2>&1
cpu_rc=$?
echo "CPU rc=$cpu_rc"; grep -E "^To be conformant|^#REPORT" "$LOGS/full_CPU.log"
# #REPORT fields (after FILTERED/ALL): total disabled run run passed failed; a missing report means the run died
cpu_rep="$(grep '^#REPORT' "$LOGS/full_CPU.log" | tail -1 | sed 's/(version.*//')"
cpu_bad=0
if [ "$cpu_rc" -ne 0 ] || [ -z "$cpu_rep" ] || [ "$(awk '{print $NF}' <<< "$cpu_rep")" != "0" ]; then
  echo "CPU not clean: rc=$cpu_rc, report: ${cpu_rep:-missing}"; cpu_bad=1
fi

echo "== GPU target (HIP device $HIP_DEV), one process per suite"
: > "$LOGS/gpu_suites/summary.txt"
for s in $(cat "$LOGS/suites.txt"); do
  start=$(date +%s)
  AGO_DEFAULT_TARGET=GPU LLVM_PROFILE_FILE="$PROFRAW/GPU/${s}_%p.profraw" \
    timeout -k 20 1200 ./bin/vx_test_conformance --filter="${s}.*" > "$LOGS/gpu_suites/${s}.log" 2>&1
  echo "$s rc=$? secs=$(( $(date +%s) - start )) $(grep '^#REPORT' "$LOGS/gpu_suites/${s}.log" | tail -1)" >> "$LOGS/gpu_suites/summary.txt"
done

# A suite without a #REPORT line (crashed, or killed by the timeout) counts as not clean.
sed 's/(version.*//' "$LOGS/gpu_suites/summary.txt" | awk '{n++}
  /#REPORT/ {f+=$NF; p+=$(NF-1); r+=$(NF-2); if ($2!="rc=0" || $NF!=0) bad=bad" "$1"("$2", fail="$NF")"; next}
  {bad=bad" "$1"("$2", no report)"}
  END {print n" suites: "r" run, "p" passed, "f" failed"; print "not clean:"(bad==""?" none":bad); exit(bad!="")}'
gpu_bad=$?
echo "suites with GPU fence timeouts: $(grep -l 'fence timeout' "$LOGS"/gpu_suites/*.log 2>/dev/null | wc -l)"
if [ "$cpu_bad" -ne 0 ] || [ "$gpu_bad" -ne 0 ]; then echo "02_run_cts: FAILED (see above); the profiles were still written"; exit 1; fi
