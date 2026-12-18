#!/usr/bin/env python3
"""The utilization table (one line per state point, the delivered table's labels) at the co-simulated step: as
fold_states.py, the step is step_noc_us + layers x (<fabric> - noc span) per layer and the utilizations scale by its
change; L1 is the state row's l1_bw_pct when it has one, else the delivered table's.

  util_table.py <results.csv> <aiclk_states.csv> <fabric: bank|hub> <util_table.csv>
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fold_states import L1  # noqa: E402

REGIME = {"S0": "Prefill", "S1": "L1-bound decode", "S2A": "No-prefetch decode", "S2B": "HBM-bound decode"}
SCENARIO = {
    "Ladder layer prefill": "Ladder layer", "EP24+CP24 prefill": "EP24+CP24",
    "Ladder layer u1": "Ladder layer, 1 user per SiP", "Ladder layer u4": "Ladder layer, 4 users per SiP",
    "Ladder tray u32 no-prefetch": "Ladder tray, 32 users per SiP", "EP192 no-prefetch u32": "EP192, 32 users per SiP",
    "Ladder tray u32": "Ladder tray, 32 users per SiP (prefetch)",
    "EP192 prefetch u32": "EP192 prefetch, 32 users per SiP",
    "EP192 flat u64": "EP192 flat, 64 users per SiP", "EP192 flat u128": "EP192 flat, 128 users per SiP",
}


def main(results, states, fabric, out_path):
    base = {r["point"]: r for r in csv.DictReader(open(states))}
    runs = {}
    for r in csv.DictReader(open(results)):
        runs.setdefault(r["point"], {})[r["fabric"]] = r
    out = []
    for p, f in runs.items():
        b, mhz = base[p], int(f["noc"]["aiclk_mhz"])
        stall = (int(f[fabric]["clocks"]) - int(f["noc"]["clocks"])) / mhz
        step, new = float(b["step_us"]), float(b["step_noc_us"]) + float(b["layers_per_step"]) * stall
        k = step / new
        l1 = float(b["l1_bw_pct"]) if b.get("l1_bw_pct") else L1[p]
        out.append(dict(state=b["state"], workload_regime=REGIME[b["state"]], scenario=SCENARIO[p],
                        aiclk_ghz=f"{mhz / 1000:.2f}", step_increase_pct=round(100 * (new / step - 1), 1),
                        hbm_pct=round(float(b["hbm_pct"]) * k, 1), l1_pct=round(l1 * k, 1),
                        fpu_pct=round(float(b["fpu_pct"]) * k, 1), sfpu_pct=round(float(b["sfpu_pct"]) * k, 1),
                        noc_pct=f"{float(b['noc_mean_pct']) * k:.2f}"))
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(",".join(str(v) for v in r.values()))


if __name__ == "__main__":
    main(*sys.argv[1:5])
