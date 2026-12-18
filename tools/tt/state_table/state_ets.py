#!/usr/bin/env python3
"""The state table's MoE layers as ASTRA-sim runs: each sizing row's routed-expert matmuls (moe_expert's --op list,
each op's blocks split over the chunks as moe_expert splits them) as a chain of tt_op COMP nodes, one system config
per fabric at the row's AICLK.

  state_ets.py make <sizing.csv> <out dir> [op cache]      r<row>/layer.<rank>.et, r<row>/system_<fabric>.json
  state_ets.py collect <sizing.csv> <out dir> <results>    layer clocks per row and fabric from the timelines

  HBM_HUB=<Trizor cluster config, relative to tt-nocsim>   also the fabric "hub": bank with each tile's HBM hub
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tt_et import parse_op, write_chain  # noqa: E402

HBM_HUB = os.environ.get("HBM_HUB", "")
FABRICS = ("int", "noc", "bank") + (("hub",) if HBM_HUB else ())
NPUS = 4
SYSTEM = {
    "scheduling-policy": "LIFO", "endpoint-delay": 10, "active-chunks-per-dimension": 1,
    "preferred-dataset-splits": 4, "all-reduce-implementation": ["ring"], "all-gather-implementation": ["ring"],
    "reduce-scatter-implementation": ["ring"], "all-to-all-implementation": ["ring"],
    "collective-optimization": "localBWAware", "local-mem-bw": 1600, "boost-mode": 0, "roofline-enabled": 0,
    "peak-perf": 900, "tt-cosim-enabled": 1, "tt-cosim-nocclk-mhz": 1500,
}


def rows(sizing):
    return list(enumerate(csv.DictReader(open(sizing)), 1))


def layer(row):
    chunks = int(row["chunks"])
    nodes = []
    for c in range(chunks):
        for k, spec in enumerate(row["ops"].split(";")):
            op = parse_op(spec)
            share = op["tt_blocks"] * (c + 1) // chunks - op["tt_blocks"] * c // chunks
            if share:
                nodes.append((f"c{c}_op{k}", dict(op, tt_blocks=share), 0))
    return nodes


def make(sizing, out, cache=""):
    for i, row in rows(sizing):
        d = os.path.join(out, f"r{i}")
        write_chain(os.path.join(d, "layer"), layer(row), NPUS)
        for fab in FABRICS:
            cfg = dict(SYSTEM, **{"tt-cosim-aiclk-mhz": int(row["aiclk_mhz"]),
                                  "tt-cosim-fabric": "bank" if fab == "hub" else fab,
                                  "tt-cosim-timeline": os.path.join(d, f"timeline_{fab}.csv")})
            if fab == "hub":
                cfg["tt-cosim-hbm-hub"] = HBM_HUB
            if cache:
                cfg["tt-cosim-cache"] = os.path.abspath(cache)
            with open(os.path.join(d, f"system_{fab}.json"), "w") as f:
                json.dump(cfg, f, indent=4)
    print(len(rows(sizing)))


def collect(sizing, out, results):
    with open(results, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "state", "point", "aiclk_mhz", "fabric", "clocks", "ops", "layer_ns"])
        for i, row in rows(sizing):
            want = len(layer(row))
            for fab in FABRICS:
                t = [r for r in csv.DictReader(open(os.path.join(out, f"r{i}", f"timeline_{fab}.csv")))
                     if r["rank"] == "0"]
                if len(t) != want:
                    sys.exit(f"state_ets: r{i} {fab}: {len(t)} timeline lines, want {want}")
                w.writerow([i, row["state"], row["point"], row["aiclk_mhz"], fab, sum(int(r["clocks"]) for r in t),
                            len(t), max(int(r["end_ns"]) for r in t)])


if __name__ == "__main__":
    {"make": make, "collect": collect}[sys.argv[1]](*sys.argv[2:])
