#!/bin/bash
# State-table co-sim: each row of inputs/tt/state_table/sizing.csv as one MoE layer on a TZR6.C32 die (ttsim's
# moe_expert, its routed-expert matmuls by shape), on ttsim's internal NoC (int), tt-nocsim (noc) and tt-nocsim with
# the L1 bank model (bank), at the row's AICLK with the NoC at 1.5 GHz; then the state table (fold_states.py).
# Build first: build/astra_htsim/build.sh --tt-cosim.
#   run_states.sh [out dir]   default build/astra_htsim/build_tt_cosim/state_table
#   NOCSIM_PREFIX             tt-nocsim's conda environment (default: $CONDA_PREFIX)
#   SIZING, JOBS              another sizing csv; parallel runs (default 24)
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
TTSIM=$ROOT/extern/compute_backend/ttsim
NOCSIM=$ROOT/extern/noc_backend/tt-nocsim
MOE=$TTSIM/tests/_out/moe_expert
SIM=$TTSIM/src/_out/tzr_c32_cosim/libttsim.so
FAB=$ROOT/build/astra_htsim/build_tt_cosim/tt-nocsim/libtt_nocsim_ttsim_fabric.so
SIZING=${SIZING:-$ROOT/inputs/tt/state_table/sizing.csv}
OUT=$(mkdir -p "${1:-$ROOT/build/astra_htsim/build_tt_cosim/state_table}" && cd "${1:-$ROOT/build/astra_htsim/build_tt_cosim/state_table}" && pwd)
PREFIX=${NOCSIM_PREFIX:-${CONDA_PREFIX:-}}
for f in "$MOE" "$SIM" "$FAB"; do
  [ -e "$f" ] || { echo "run_states: no $f; run build/astra_htsim/build.sh --tt-cosim" >&2; exit 1; }
done
[ -n "$PREFIX" ] || { echo "run_states: set NOCSIM_PREFIX to tt-nocsim's conda environment" >&2; exit 1; }
BASE="config=$NOCSIM/configs/trizor/trizor_tzr6_c32_die.yaml;noc=$NOCSIM/configs/trizor/noc_trizor.yaml;xoff=1;yoff=1"
BANK="arg=-p;arg=top.l1_endpoint*.params.l1_bank_model;arg=qsr"
mkdir -p "$OUT/runs"

one() {
  local idx=$1 fab=$2 st point mhz chunks bytes out_bytes ops
  IFS=, read -r st point mhz chunks bytes out_bytes _ _ _ _ _ ops <<<"$(sed -n "$((idx + 1))p" "$SIZING")"
  local args=() work=()
  case $fab in
    noc) args=(--noc-fabric "$FAB" --noc-fabric-args "${BASE};aiclk=${mhz};nocclk=1500") ;;
    bank) args=(--noc-fabric "$FAB" --noc-fabric-args "${BASE};aiclk=${mhz};nocclk=1500;${BANK}") ;;
  esac
  for o in ${ops//;/ }; do work+=(--op "$o"); done
  LD_LIBRARY_PATH=$PREFIX/lib "$MOE" --aiclk-mhz "$mhz" --experts 4 --sources 16 --chunks "$chunks" --bytes "$bytes" \
    --out-bytes "$out_bytes" "${work[@]}" --sim "$SIM" "${args[@]}" >"$OUT/runs/r${idx}_${fab}.txt" 2>"$OUT/runs/r${idx}_${fab}.err"
  echo "r${idx}_${fab} exit $?"
}
export -f one
export MOE SIM FAB SIZING OUT PREFIX BASE BANK

n=$(($(wc -l <"$SIZING") - 1))
for i in $(seq 1 "$n"); do for f in int noc bank; do echo "$i $f"; done; done | xargs -P "${JOBS:-24}" -n 2 bash -c 'one "$0" "$1"'

echo "row,state,point,aiclk_mhz,fabric,clocks,compute,not_hidden,checksum" >"$OUT/results.csv"
fail=0
for i in $(seq 1 "$n"); do
  IFS=, read -r st point mhz _ <<<"$(sed -n "$((i + 1))p" "$SIZING")"
  for f in int noc bank; do
    t="$OUT/runs/r${i}_${f}.txt"
    l=$(grep -E '^clocks ' "$t" | tail -1)
    [ -n "$l" ] && grep -q 'moe_expert PASSED' "$t" || { echo "run_states: r${i}_${f} failed, see $t and .err" >&2; fail=1; continue; }
    c=$(awk '{print $2}' <<<"$l"); k=$(sed -E 's/.*compute ([0-9]+).*/\1/' <<<"$l"); h=$(sed -E 's/.*not hidden (-?[0-9]+).*/\1/' <<<"$l")
    s=$(grep -E '^L1 checksum' "$t" | awk '{print $3}')
    echo "$i,$st,$point,$mhz,$f,$c,$k,$h,$s" >>"$OUT/results.csv"
  done
done
[ $fail = 0 ] || exit 1
python3 "$ROOT/tools/tt/state_table/fold_states.py" "$OUT/results.csv" "$SIZING" "$ROOT/inputs/tt/state_table/aiclk_states.csv" \
  "$OUT/state_table.csv"
