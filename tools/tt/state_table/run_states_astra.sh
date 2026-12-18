#!/bin/bash
# State-table co-sim through the ASTRA-sim binary: each row of inputs/tt/state_table/sizing.csv as one MoE layer of
# tt_op COMP nodes (state_ets.py), timed by the tt-cosim compute backend on ttsim's internal NoC (int), tt-nocsim (noc)
# and tt-nocsim with the L1 bank model (bank); then the state table (fold_states.py). Compute only: the layer's
# dispatch and combine are not in the ET (run_states.sh has them, in moe_expert).
# Build first: build/astra_htsim/build.sh --tt-cosim and build/astra_analytical/build.sh.
#   run_states_astra.sh [out dir]   default build/astra_htsim/build_tt_cosim/state_table_astra
#   NOCSIM_PREFIX                   tt-nocsim's conda environment (default: $CONDA_PREFIX)
#   SIZING, STATES, JOBS            another sizing csv and its baseline states; parallel runs (default 24)
#   CACHE                           op cache to use (default: tt-cosim's shared one)
#   HBM_HUB                         also the fabric "hub", bank with the tiles' HBM hubs on this Trizor cluster config
#                                   (configs/trizor/cluster/neo_cluster.yaml; a build with DRAMSYS_PREFIX)
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
BIN=$ROOT/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware
SIZING=${SIZING:-$ROOT/inputs/tt/state_table/sizing.csv}
OUT=$(mkdir -p "${1:-$ROOT/build/astra_htsim/build_tt_cosim/state_table_astra}" &&
  cd "${1:-$ROOT/build/astra_htsim/build_tt_cosim/state_table_astra}" && pwd)
export NOCSIM_PREFIX=${NOCSIM_PREFIX:-${CONDA_PREFIX:-}}
[ -x "$BIN" ] || { echo "run_states_astra: no $BIN; run build/astra_analytical/build.sh" >&2; exit 1; }
[ -n "$NOCSIM_PREFIX" ] || { echo "run_states_astra: set NOCSIM_PREFIX to tt-nocsim's conda environment" >&2; exit 1; }
PY=${PYTHON:-python3}

n=$("$PY" "$ROOT/tools/tt/state_table/state_ets.py" make "$SIZING" "$OUT" "${CACHE:-}") || exit 1

one() {
  local d=$OUT/r$1
  (cd "$d" && "$BIN" --workload-configuration="$d/layer" --system-configuration="$d/system_$2.json" \
    --remote-memory-configuration="$ROOT/examples/remote_memory/analytical/no_memory_expansion.json" \
    --network-configuration="$ROOT/examples/network/analytical/Ring_4npus.yml" >"$d/run_$2.txt" 2>&1)
  echo "r$1_$2 exit $?"
}
export -f one
export OUT ROOT BIN HBM_HUB=${HBM_HUB:-}

for i in $(seq 1 "$n"); do for f in int noc bank ${HBM_HUB:+hub}; do echo "$i $f"; done; done |
  xargs -P "${JOBS:-24}" -n 2 bash -c 'one "$0" "$1"'

"$PY" "$ROOT/tools/tt/state_table/state_ets.py" collect "$SIZING" "$OUT" "$OUT/results.csv" || exit 1
"$PY" "$ROOT/tools/tt/state_table/fold_states.py" "$OUT/results.csv" "$SIZING" \
  "${STATES:-$ROOT/inputs/tt/state_table/aiclk_states.csv}" "$OUT/state_table.csv"
