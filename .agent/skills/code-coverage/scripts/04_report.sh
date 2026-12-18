#!/bin/bash
# Step 4: merge profiles and report coverage for libopenvx.so + libvxu.so
#   cts_only        = CTS on CPU + GPU
#   ctest_only      = MIVisionX ctest on CPU + GPU
#   cts_plus_ctest  = CTS + ctest (the 82.31% baseline)
#   all             = CTS + ctest + coverage_extended with the kernel fuzzer (step 3b; the 90% number)
set -uo pipefail
source "$(dirname "$0")/env.sh"
L="$INSTALL/lib"
# llvm-cov applies the ignore regex to FULL paths. If the checkout/install path itself contains
# "test" or "conformance" every file would be silently excluded and coverage would read ~0%.
IGN="${COV_IGNORE_REGEX:-(test|conformance)}"     # default matches the baseline run
if [[ "$MIVX_SRC$INSTALL" =~ $IGN ]]; then
  echo "ERROR: path '$MIVX_SRC' or '$INSTALL' matches ignore regex '$IGN' - move the checkout/WORK dir or set COV_IGNORE_REGEX"; exit 1
fi
[ -x "$LLVM_BIN/llvm-cov" ] || { echo "llvm-cov not found (LLVM_BIN=$LLVM_BIN)"; exit 1; }

mk() { n=$1; shift
  O="$COV/$n"; rm -rf "$O"; mkdir -p "$O"
  find -L "$@" -name '*.profraw' -size +0 > "$O/list.txt" 2>/dev/null   # -L: profile dirs may be symlinks
  echo "[$n] profraw files: $(wc -l < "$O/list.txt")"
  # every input dir must contribute: a missing one would silently give a lower, wrong number
  for d in "$@"; do
    if [ -z "$(find -L "$d" -name '*.profraw' -size +0 -print -quit 2>/dev/null)" ]; then
      echo "   ERROR: no .profraw files in $d (did the step that writes them run?) - skipping report '$n'"; return 1
    fi
  done
  "$LLVM_BIN/llvm-profdata" merge -sparse --failure-mode=all -f "$O/list.txt" -o "$O/cov.profdata" 2> "$O/merge.err" \
    || { echo "   ERROR: llvm-profdata merge failed ($O/merge.err)"; return 1; }
  # libopenvx.so is the primary object; libvxu.so is added with -object. Test sources are excluded.
  local args=("$L/libopenvx.so" -object "$L/libvxu.so" -instr-profile="$O/cov.profdata" -ignore-filename-regex="$IGN")
  # HTML via llvm-cov show: no lcov/genhtml needed (often not installable without sudo)
  "$LLVM_BIN/llvm-cov" report "${args[@]}" > "$O/report.txt" 2> "$O/err.txt" \
    && "$LLVM_BIN/llvm-cov" export "${args[@]}" -format=text > "$O/coverage.json" 2>> "$O/err.txt" \
    && "$LLVM_BIN/llvm-cov" export "${args[@]}" -format=lcov > "$O/coverage.lcov" 2>> "$O/err.txt" \
    && "$LLVM_BIN/llvm-cov" show "${args[@]}" -format=html -output-dir="$O/html" > /dev/null 2>> "$O/err.txt" \
    || { echo "   ERROR: llvm-cov failed ($O/err.txt)"; return 1; }
  python3 - "$O" <<'EOF'
import json,sys
t=json.load(open(sys.argv[1]+'/coverage.json'))['data'][0]['totals']
print("   "+"  ".join(f"{k}: {t[k]['covered']}/{t[k]['count']} = {t[k]['percent']:.2f}%" for k in ('lines','functions','regions','branches')))
EOF
}
failed=""
mk cts_only       "$PROFRAW/CPU" "$PROFRAW/GPU"                                             || failed="$failed cts_only"
mk ctest_only     "$PROFRAW/CTEST_CPU" "$PROFRAW/CTEST_GPU"                                 || failed="$failed ctest_only"
mk cts_plus_ctest "$PROFRAW/CPU" "$PROFRAW/GPU" "$PROFRAW/CTEST_CPU" "$PROFRAW/CTEST_GPU"   || failed="$failed cts_plus_ctest"
# step 3b (coverage_extended including the kernel fuzzer) on top: the headline number once 3b has run
if ls "$PROFRAW"/CE_CPU/*.profraw > /dev/null 2>&1; then
  mk all "$PROFRAW/CPU" "$PROFRAW/GPU" "$PROFRAW/CTEST_CPU" "$PROFRAW/CTEST_GPU" "$PROFRAW/CE_CPU" "$PROFRAW/CE_GPU" \
    || failed="$failed all"
else
  echo "[all] skipped: no step 3b profiles in $PROFRAW/CE_CPU"
fi
if [ -n "$failed" ]; then echo "04_report: FAILED reports:$failed - do not use their numbers"; exit 1; fi
echo "Reports: $COV/{cts_only,ctest_only,cts_plus_ctest,all}/{report.txt,coverage.json,coverage.lcov,html/index.html}"
