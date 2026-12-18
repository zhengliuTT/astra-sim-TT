#!/usr/bin/env python3
"""A whole decode step through the ASTRA-sim binary, and its utilizations from the run.

The step is the decode ET the state table's step came from (ep192_prefetch_timeline.load_point: a Ladder stage's
first rank, or EP192's rank 0), unrolled over back-to-back tokens as that replay does:
  matmuls        tt_op COMP nodes, one tile's share (tt_tensix_run's shapes, uno_ref/ref_ops.csv), timed by ttsim and
                 tt-nocsim (bank fabric, each tile's HBM hub); hot / cold expert ops keep their memory channel
  communication  replayed at the replay's duration plus the phase's tt-nocsim on-package time (step_noc_us), beside
                 the compute, one at a time
The step is the steady token: the run's wall time with three tokens less that with two. The Vector Unit work of a
token (tzr6_aiclk_state_sfpu_noc.layer_elements, one tile's share of each kernel) runs as tt_op eltwise nodes on
their own, off the step as in the state table; top-k is that table's model (no tt_op kernel).

  step_util.py <point> <out dir>     point: a POINTS label; writes <out dir>/util.csv
  NOCSIM_PREFIX                      tt-nocsim's conda environment
  HBM_HUB                            Trizor cluster config (default configs/trizor/cluster/neo_cluster.yaml)
"""
import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools/tt"), str(ROOT / "examples/scripts")]
from tt_et import eltwise, matmul, write_graph  # noqa: E402
import ep192_prefetch_timeline as T  # noqa: E402
import tzr6_aiclk_state_sfpu_noc as S  # noqa: E402
import tzr6_aiclk_state_util as U  # noqa: E402

REF = ROOT / "examples/results/cosim_stage5/uno_ref/ref_ops.csv"
STATES = ROOT / "inputs/tt/state_table/aiclk_states_no_prefetch.csv"
NOC = Path("/tmp/zl_state_noc/work")
BIN = ROOT / "build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware"
BITS = {"Float16_b": 16, "Bfp8_b": 8, "Bfp4_b": 4}
NPUS = 4
SYSTEM = {
    "scheduling-policy": "LIFO", "endpoint-delay": 10, "active-chunks-per-dimension": 1,
    "preferred-dataset-splits": 4, "all-reduce-implementation": ["ring"], "all-gather-implementation": ["ring"],
    "reduce-scatter-implementation": ["ring"], "all-to-all-implementation": ["ring"],
    "collective-optimization": "localBWAware", "local-mem-bw": 1600, "boost-mode": 0, "roofline-enabled": 0,
    "peak-perf": 900, "tt-cosim-enabled": 1, "tt-cosim-nocclk-mhz": 1500, "tt-cosim-fabric": "bank",
    "concurrent-mem-channels": 1,
}
POINTS = {
    "Ladder layer u1": dict(state="S1", model="v4pro_layer", u=1, mhz=1550),
    "Ladder layer u4": dict(state="S1", model="v4pro_layer", u=4, mhz=1550),
    "Ladder tray u32 no-prefetch": dict(state="S2A", model="v4pro_tray", u=32, mhz=1550),
    "EP192 no-prefetch u32": dict(state="S2A", model="v4pro", u=32, mhz=1550),
    "EP192 flat u64": dict(state="S2B", model="v4pro", u=64, mhz=1000),
    "EP192 flat u128": dict(state="S2B", model="v4pro", u=128, mhz=1000),
}


def shapes(model, u, mhz):
    """{op: matmul attributes} of one tile's share, the base case."""
    out = {}
    for r in csv.DictReader(open(REF)):
        if (r["model"], r["u"], int(r["ai_mhz"]), r["case"]) != (model, str(u), mhz, "base") or \
                not r["stats"].startswith("stats_m43_") or r["op"] in out:
            continue
        ct = max(int(r["ct"]), 1)
        if r["rt"] != "1" or int(r["c_units"]) % ct:
            sys.exit(f"step_util: {model} u{u} {r['op']}: rt={r['rt']} c_units={r['c_units']} ct={ct}")
        out[r["op"]] = matmul(int(r["c_units"]) // ct, ct, int(r["kt"]), BITS[r["fmt_a"]], BITS[r["fmt_b"]], r["mem_b"])
    return out


def ref_name(pt, name):
    if name == "dsv4_lm_head":
        return "lm_head"
    m = re.match(r"dsv4_l(\d+)_(.+)", name)
    key = next(k for k in pt["types"][pt["layers"][m.group(1)]] if k.split("@")[0] == m.group(2))
    return key.replace("@", "_")


def step_nodes(p, pt, ops, noc, tokens):
    mm = shapes(p["model"], p["u"], p["mhz"])
    wl = S.NOC_WL[p["model"]]
    first = min(o.nid for o in ops.values() if o.name in ("dsv4_tok_embeddings", "dsv4_pp_recv"))
    last = max(o.nid for o in ops.values() if o.name.startswith("dsv4_lm_head") or o.name == "dsv4_pp_send")
    span = max(ops) + 1
    nodes, counts, missing = [], Counter(), set()
    for t in range(tokens):
        for o in sorted(ops.values(), key=lambda o: o.nid):
            deps = [d + t * span for d in o.deps] + ([last + (t - 1) * span] if o.nid == first and t else [])
            if o.comm:
                m = re.match(r"dsv4_(?:l\d+_)?(\w+)$", o.name)
                ph = S.COMM.get(m.group(1)) if m else None
                counts[ph] += (t == 0) and ph is not None
                attrs = {"is_cpu_op": True,
                         "duration_ns": max(1, round(o.t_base + (S.delta_ns(noc, wl, p["u"], ph) if ph else 0.0)))}
            else:
                ref = ref_name(pt, o.name)
                if ref not in mm:
                    missing.add(ref)
                    continue
                attrs = dict(mm[ref], **({"ttsim_mem_channel": o.chan} if o.chan else {}))
            nodes.append((o.nid + t * span, f"{o.name}_t{t}", attrs, deps))
    if missing:
        sys.exit(f"step_util: no tt_tensix_run shape for {sorted(missing)}")
    return nodes, +counts


def sfpu_nodes(pt, layers, kc, cpc):
    """One token's Vector Unit kernels on one tile, and the top-k engine cycles of the state table's model."""
    nodes, topk = [], 0.0
    for lay in layers:
        seq = pt["types"][pt["layers"][str(lay)]]
        for cls, n in S.layer_elements(pt["ops"], seq, True).items():
            vectors = -(-n // (S.LANES * T.CORES))
            for k in S.KERNELS[cls] if vectors else ():
                i = len(nodes)
                nodes.append((i, f"dsv4_l{lay}_{cls}_{k}", eltwise(k, vectors), [i - 1] if i else []))
        topk += S.layer_sfpu(pt["ops"], seq, kc, cpc, True)["topk"]
    return nodes, topk / S.ENGINES


def run(d, tag, mhz):
    cfg = dict(SYSTEM, **{"tt-cosim-aiclk-mhz": mhz, "tt-cosim-timeline": str(d / f"timeline_{tag}.csv"),
                          "tt-cosim-hbm-hub": os.environ.get("HBM_HUB", "configs/trizor/cluster/neo_cluster.yaml")})
    (d / f"system_{tag}.json").write_text(json.dumps(cfg, indent=4))
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    r = subprocess.run([str(BIN), f"--workload-configuration={d / tag}", f"--system-configuration={d / f'system_{tag}.json'}",
                        f"--remote-memory-configuration={ROOT / 'examples/remote_memory/analytical/no_memory_expansion.json'}",
                        f"--network-configuration={ROOT / 'examples/network/analytical/Ring_4npus.yml'}"],
                       cwd=d, env=env, capture_output=True, text=True)
    (d / f"run_{tag}.txt").write_text(r.stdout + r.stderr)
    walls = [int(w) for w in re.findall(r"sys\[\d+\] finished, (\d+) cycles", r.stdout + r.stderr)]
    if r.returncode or not walls:
        sys.exit(f"step_util: {tag} failed (exit {r.returncode}); see {d / f'run_{tag}.txt'}")
    return max(walls), [x for x in csv.DictReader(open(d / f"timeline_{tag}.csv")) if x["rank"] == "0"]


def main(point, out):
    p = POINTS[point]
    d = Path(out).resolve()
    d.mkdir(parents=True, exist_ok=True)
    T.use_sip("tzr6", U.CLOCKS[p["mhz"]])
    T.CYC_MHZ = p["mhz"]
    _, spec = T.load_cycles()
    pt = spec[p["model"]][str(p["u"])]
    ops, _, _, _ = T.load_point("128k", p["u"], p["model"])
    noc = S.load_noc(NOC)
    for tokens in (2, 3):
        nodes, counts = step_nodes(p, pt, ops, noc, tokens)
        write_graph(str(d / f"step{tokens}"), nodes, NPUS)
    layers = sorted({o.layer for o in ops.values() if o.layer >= 0 and not o.comm})
    snodes, topk = sfpu_nodes(pt, layers, S.kernel_cycles(), S.topk_cpc())
    write_graph(str(d / "sfpu"), snodes, NPUS)
    wall2, _ = run(d, "step2", p["mhz"])
    wall3, tl = run(d, "step3", p["mhz"])
    _, sl = run(d, "sfpu", p["mhz"])
    period = wall3 - wall2
    tok = [x for x in tl if x["name"].endswith("_t2")]
    want = sum(1 for o in ops.values() if not o.comm)
    if len(tok) != want or len(sl) != len(snodes):
        sys.exit(f"step_util: {len(tok)} of {want} matmuls, {len(sl)} of {len(snodes)} Vector Unit kernels timed")
    tot = {k: sum(int(x[k]) for x in tok) for k in ("busy", "hbm_bytes", "l1_bytes")}
    clk = period * p["mhz"] / 1000
    base = next(r for r in csv.DictReader(open(STATES)) if r["point"] == point)
    sfpu_busy = sum(int(x["busy"]) for x in sl)
    row = dict(state=p["state"], point=point, aiclk_mhz=p["mhz"], step_us=round(period / 1e3, 3),
               step_model_us=float(base["step_us"]), step_noc_model_us=float(base["step_noc_us"]),
               step_increase_pct=round(100 * (period / 1e3 / float(base["step_us"]) - 1), 1),
               hbm_pct=round(100 * tot["hbm_bytes"] * T.CORES / (period * 1e-9 * T.HBM_PEAK), 1),
               l1_pct=round(100 * tot["l1_bytes"] / (clk * U.PORT_B_PER_CLK), 1),
               fpu_pct=round(100 * tot["busy"] / clk, 1),
               sfpu_pct=round(100 * (sfpu_busy + topk) / clk, 1), sfpu_topk_model_pct=round(100 * topk / clk, 1),
               noc_pct=round(S.noc_step(noc, S.NOC_WL[p["model"]], p["u"], counts, period)["noc_mean_pct"], 2),
               matmuls=want, sfpu_kernels=len(snodes), comm_phases=" ".join(f"{k}x{v}" for k, v in sorted(counts.items())))
    with open(d / "util.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
        w.writeheader()
        w.writerow(row)
    print(",".join(f"{k}={v}" for k, v in row.items()))


if __name__ == "__main__":
    main(*sys.argv[1:3])
