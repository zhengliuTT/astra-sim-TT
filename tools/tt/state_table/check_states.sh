#!/bin/bash
# Regression for the eight state rows: run_states.sh (moe_expert) and run_states_astra.sh (ASTRA-sim, its own empty op
# cache) into a new directory, and their results.csv against inputs/tt/state_table/expected_{moe,astra}.csv, exactly.
# After an intended change, copy the new results.csv files over the expected ones.
#   check_states.sh [moe|astra]   default both
#   NOCSIM_PREFIX, PYTHON, JOBS   as for the run scripts
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
EXP=$ROOT/inputs/tt/state_table
mkdir -p "$ROOT/build/astra_htsim/build_tt_cosim"
OUT=$(mktemp -d "$ROOT/build/astra_htsim/build_tt_cosim/state_check.XXXXXX")
fail=0

check() {
  if diff "$EXP/expected_$1.csv" "$OUT/$1/results.csv" >"$OUT/$1.diff"; then
    echo "check_states: $1 PASSED"
  else
    echo "check_states: $1 FAILED (expected, then got):"
    cat "$OUT/$1.diff"
    fail=1
  fi
}

if [ "${1:-moe}" = moe ] || [ -z "${1:-}" ]; then
  "$ROOT/tools/tt/state_table/run_states.sh" "$OUT/moe" >"$OUT/moe.log" 2>&1 || { echo "check_states: run_states.sh failed, see $OUT/moe.log"; fail=1; }
  [ -f "$OUT/moe/results.csv" ] && check moe
fi
if [ "${1:-astra}" = astra ] || [ -z "${1:-}" ]; then
  CACHE=$OUT/astra/op_cache.csv "$ROOT/tools/tt/state_table/run_states_astra.sh" "$OUT/astra" >"$OUT/astra.log" 2>&1 ||
    { echo "check_states: run_states_astra.sh failed, see $OUT/astra.log"; fail=1; }
  [ -f "$OUT/astra/results.csv" ] && check astra
fi
chmod -R a+rwX "$OUT"
echo "check_states: $OUT"
exit $fail
