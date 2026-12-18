"""State table at the co-simulated step: step_noc_us (package NoC replay) + MoE layers x (bank - noc span) per layer,
the other utilizations scaled by the step's change.

  fold_states.py <results.csv> <sizing.csv> <aiclk_states.csv> <state_table.csv>
"""
import csv
import sys

# the delivered table's aggregate L1 bandwidth, % by point
L1 = {"Ladder layer prefill": 21, "EP24+CP24 prefill": 28, "Ladder layer u1": 34, "Ladder layer u4": 38,
      "Ladder tray u32": 31, "EP192 prefetch u32": 19, "EP192 flat u64": 16, "EP192 flat u128": 19}


def main(results, sizing, states, out_path):
    base = {r["point"]: r for r in csv.DictReader(open(states))}
    size = {r["point"]: r for r in csv.DictReader(open(sizing))}
    runs = {}
    for r in csv.DictReader(open(results)):
        runs.setdefault(r["point"], {})[r["fabric"]] = r
    out = []
    for p, f in runs.items():
        b, mhz = base[p], int(size[p]["aiclk_mhz"])
        stall = (int(f["bank"]["clocks"]) - int(f["noc"]["clocks"])) / mhz
        step, step_noc = float(b["step_us"]), float(b["step_noc_us"])
        new = step_noc + float(b["layers_per_step"]) * stall
        k = step / new
        out.append(dict(state=b["state"], point=p, aiclk_mhz=mhz, step_us=round(step, 1), step_noc_us=round(step_noc, 1),
                        bank_stall_us_layer=round(stall, 3), step_cosim_us=round(new, 1),
                        step_cosim_pct=round(100 * (new / step - 1), 1),
                        hbm_pct=round(float(b["hbm_pct"]) * k, 1),
                        l1_pct=round((float(b["l1_bw_pct"]) if b.get("l1_bw_pct") else L1[p]) * k, 1),
                        fpu_pct=round(float(b["fpu_pct"]) * k, 1), sfpu_pct=round(float(b["sfpu_pct"]) * k, 1),
                        noc_mean_pct=round(float(b["noc_mean_pct"]) * k, 2)))
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(",".join(str(v) for v in r.values()))


if __name__ == "__main__":
    main(*sys.argv[1:5])
