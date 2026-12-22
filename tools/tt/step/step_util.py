#!/usr/bin/env python3
"""The state-table scenarios through the ASTRA-sim binary, and their utilizations and per-op timelines from the runs.

Each scenario of tzr6_state_op_timeline_xlsx.SCENARIOS as the work its per-op sheet shows:
  decode   the decode ET the state table's step came from (ep192_prefetch_timeline.load_point: a Ladder stage's
           first rank, or EP192's rank 0), unrolled over back-to-back tokens as that replay does; the step is the
           steady token, the run's end with three tokens less that with two. The Vector Unit work of a token runs on
           its own, off the step, as in the state table.
  prefill  the sheet's sample: pipeline receive, then per layer dispatch, the matmuls, the Vector Unit work and
           combine, one after another, then pipeline send; the step is the run's end.
  matmuls        tt_op COMP nodes, one tile's share (tt_tensix_run's shapes, uno_ref/ref_ops.csv; decode the base
                 case, prefill B in HBM at Uno's per-core HBM rate), timed by ttsim and tt-nocsim (bank fabric, each
                 tile's HBM hub); hot / cold expert ops keep their memory channel; an output bigger than one tile's L1
                 is split along blocks into ops run back to back
  Vector Units   tt_op eltwise nodes, one tile's share of each kernel (tzr6_aiclk_state_sfpu_noc.layer_elements);
                 top-k replayed at the state table's model (no tt_op kernel)
  communication  replayed beside the compute, one at a time: decode the replay's duration plus the phase's tt-nocsim
                 on-package time (step_noc_us), prefill the phase's tt-nocsim drain time
Utilizations over the step: FPU and SFPU busy cycles, HBM bytes (the hubs', x 192 tiles) at 36.86 TB/s, L1 bytes (the
bank model's) at 3 x 512 B/clk, NoC from the phases' tt-nocsim link flits.

With --stage, a matmul with B in HBM over more than one 64-token-vector row tile (a 2-D weight, not a per-token-vector
KV) has its tile take whole weight columns over every row tile: a DMA first copies the tile's weight slice (its B
tiles over the row tiles) from HBM to L1 at Uno's per-core HBM rate and latency, replayed as a COMP node on its own
memory channel (not a CPU op, which would queue behind the communication replays), and the matmul then reads B from
L1.

  step_util.py [--stage] <out dir> [<tab> ...]   default every scenario; writes <out dir>/<tab>/{util.csv,ops.csv}
  step_util.py --table <out dir> <csv>   the utilization table of the scenarios run, in util_table.py's format
  NOCSIM_PREFIX                          tt-nocsim's conda environment
  HBM_HUB                                Trizor cluster config (default configs/trizor/cluster/neo_cluster.yaml)
"""
import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools/tt"), str(ROOT / "tools/tt/state_table"), str(ROOT / "examples/scripts")]
from tt_et import eltwise, matmul, write_graph  # noqa: E402
import ep192_prefetch_timeline as T  # noqa: E402
import tzr6_aiclk_state_prefill as PF  # noqa: E402
import tzr6_aiclk_state_sfpu_noc as S  # noqa: E402
import tzr6_aiclk_state_util as U  # noqa: E402
import tzr6_state_op_timeline_xlsx as X  # noqa: E402
from util_table import REGIME, SCENARIO  # noqa: E402

REF = ROOT / "examples/results/cosim_stage5/uno_ref/ref_ops.csv"
STATES = ROOT / "inputs/tt/state_table/aiclk_states_no_prefetch.csv"
NOC = Path("/tmp/zl_state_noc/work")
BIN = ROOT / "build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware"
BITS = {"Float16_b": 16, "Bfp8_b": 8, "Bfp4_b": 4}
NPUS = 4
DST_BYTES, SRC_BYTES, VECTOR_BYTES = 0x1C0000, 0x100000, 64      # tt_op's L1 regions per tile
L1_STREAMS = 1024                                                # tt-nocsim's L1 streams in flight
SYSTEM = {
    "scheduling-policy": "LIFO", "endpoint-delay": 10, "active-chunks-per-dimension": 1,
    "preferred-dataset-splits": 4, "all-reduce-implementation": ["ring"], "all-gather-implementation": ["ring"],
    "reduce-scatter-implementation": ["ring"], "all-to-all-implementation": ["ring"],
    "collective-optimization": "localBWAware", "local-mem-bw": 1600, "boost-mode": 0, "roofline-enabled": 0,
    "peak-perf": 900, "tt-cosim-enabled": 1, "tt-cosim-nocclk-mhz": 1500, "tt-cosim-fabric": "bank",
    "concurrent-mem-channels": 1,
}
# state-table point of each sheet
POINT = {"S0 Ladder PF": "Ladder layer prefill", "S0 EP24 CP24": "EP24+CP24 prefill",
         "S1 Ladder u1": "Ladder layer u1", "S1 Ladder u4": "Ladder layer u4",
         "S2A Tray u32": "Ladder tray u32 no-prefetch", "S2A EP192 u32": "EP192 no-prefetch u32",
         "S2B EP192 u64": "EP192 flat u64", "S2B EP192 u128": "EP192 flat u128"}
TILE_BYTES = {16: 8192, 8: 4352, 4: 2304}
HBM_B_PER_NS, HBM_PS, HBM_CLOCKS = 192.0, 68000, 33         # uno_perf.h: a core's HBM share and response latency
STAGE = False
DMA_BYTES = {}                                              # staging DMA node name: its bytes


def staged(name, attrs, spec, mhz):
    """[(DMA attrs, pieces with B in L1)] if the op stages its weights, a chunk of whole columns at a time when its
    slice is bigger than one tile's L1 for B; else [(None, its pieces)]."""
    if not STAGE or attrs["tt_b_mem"] != "hbm" or spec is None or len(spec.get("param", ())) != 2:
        return [(None, pieces(attrs))]
    rows = -(-int(prod(spec["act"][:-1])) // 64)
    if rows < 2:
        return [(None, pieces(attrs))]
    blocks, panel = attrs["tt_blocks"], attrs["tt_cols"] * attrs["tt_kt"] * TILE_BYTES[attrs["tt_b_bits"]]
    total = -(-blocks // rows) * panel
    chunks = -(-total // SRC_BYTES)
    out, done = [], 0
    for c in range(chunks):
        n = (blocks - done) // (chunks - c)
        done += n
        nbytes = -(-n // rows) * panel
        DMA_BYTES[f"{name}_dma" + (f"_c{c}" if chunks > 1 else "")] = nbytes
        ns = HBM_PS / 1000 + HBM_CLOCKS * 1000 / mhz + nbytes / HBM_B_PER_NS
        out.append(({"duration_ns": max(1, round(ns)), "ttsim_mem_channel": "dma"},
                    pieces(dict(attrs, tt_blocks=n, tt_b_mem="l1"))))
    return out


def spec_of(pt_ops, ref):
    return next((v for k, v in pt_ops.items() if k.replace("@", "_") == ref), None)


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


def pieces(attrs):
    """The op as tt_op ops that fit one tile's L1."""
    if attrs["tt_op"] == "eltwise":
        n, most = attrs["tt_vectors"], SRC_BYTES // VECTOR_BYTES
        return [dict(attrs, tt_vectors=min(most, n - i)) for i in range(0, n, most)]
    tb = {16: 8192, 8: 4352, 4: 2304}
    if attrs["tt_kt"] * tb[attrs["tt_a_bits"]] > SRC_BYTES or (attrs["tt_b_mem"] == "l1" and
                                                              attrs["tt_cols"] * attrs["tt_kt"] * tb[attrs["tt_b_bits"]] > SRC_BYTES):
        sys.exit(f"step_util: {attrs}: A or B does not fit one tile's L1")
    n, most = attrs["tt_blocks"], DST_BYTES // (attrs["tt_cols"] * 8192)
    if attrs["tt_b_mem"] == "l1":
        most = min(most, (L1_STREAMS - 4) // 8)     # a block a pass of A and of B, the output one, each over 4 ports
    return [dict(attrs, tt_blocks=min(most, n - i)) for i in range(0, n, most)]


class Graph:
    """Logical ops (an op may be several nodes, back to back) as ET nodes."""

    def __init__(self):
        self.nodes, self.last = [], {}

    def add(self, key, name, attrs, deps):
        ids = [len(self.nodes) + i for i in range(len(attrs))]
        for i, (nid, a) in enumerate(zip(ids, attrs)):
            dd = [self.last[d] for d in deps] if i == 0 else [nid - 1]
            self.nodes.append((nid, name if len(attrs) == 1 else f"{name}_p{i}", a, dd))
        self.last[key] = ids[-1]


def comm_attrs(ns):
    return [{"is_cpu_op": True, "duration_ns": max(1, round(ns))}]


def sfpu_ops(pt, layer, kc, cpc, mhz):
    """(name, attrs list) of one layer's Vector Unit work on one tile, top-k replayed at the model."""
    seq = pt["types"][pt["layers"][str(layer)]]
    out = []
    for cls, n in S.layer_elements(pt["ops"], seq, True).items():
        vectors = -(-n // (S.LANES * T.CORES))
        for k in S.KERNELS[cls] if vectors else ():
            out.append((f"dsv4_l{layer}_{cls}_{k}_sfpu", pieces(eltwise(k, vectors))))
    topk = S.layer_sfpu(pt["ops"], seq, kc, cpc, True)["topk"] / S.ENGINES / mhz * 1000
    if topk > 0:
        out.append((f"dsv4_l{layer}_topk_sfpu", [{"duration_ns": max(1, round(topk))}]))
    return out


def decode(sc, d, noc, kc, cpc):
    mhz, model, u = sc["mhz"], sc["model"], sc["users"]
    T.use_sip("tzr6", U.CLOCKS[mhz])
    T.CYC_MHZ = mhz
    _, spec = T.load_cycles()
    pt = spec[model][str(u)]
    ops, _, _, _ = T.load_point("128k", u, model)
    mm = shapes(model, u, mhz)
    wl = S.NOC_WL[model]
    first = min(o.nid for o in ops.values() if o.name in ("dsv4_tok_embeddings", "dsv4_pp_recv"))
    last = max(o.nid for o in ops.values() if o.name.startswith("dsv4_lm_head") or o.name == "dsv4_pp_send")
    order = topo(ops)
    counts = Counter()
    for tokens in (2, 3):
        g = Graph()
        for t in range(tokens):
            for o in order:
                deps = [(d_, t) for d_ in o.deps if d_ in ops] + ([(last, t - 1)] if o.nid == first and t else [])
                if o.comm:
                    m = re.match(r"dsv4_(?:l\d+_)?(\w+)$", o.name)
                    ph = S.COMM.get(m.group(1)) if m else None
                    if tokens == 2 and t == 0 and ph:
                        counts[ph] += 1
                    attrs = comm_attrs(o.t_base + (S.delta_ns(noc, wl, u, ph) if ph else 0.0))
                else:
                    ref = ref_name(pt, o.name)
                    if ref is None or ref not in mm:
                        if ref is not None:
                            sys.exit(f"step_util: {sc['tab']}: no tt_tensix_run shape for {ref}")
                        attrs = comm_attrs(o.t_base)
                    else:
                        chunks = staged(o.name, mm[ref], spec_of(pt["ops"], ref), mhz)
                        for c, (dma, ps) in enumerate(chunks):
                            sfx = f"_c{c}" if len(chunks) > 1 else ""
                            if dma is not None:
                                g.add((o.nid, t, "dma", c), f"{o.name}_dma{sfx}_t{t}", [dma], deps)
                                deps = [(o.nid, t, "dma", c)]
                            key = (o.nid, t) if c == len(chunks) - 1 else (o.nid, t, "mm", c)
                            g.add(key, f"{o.name}_t{t}",
                                  [dict(a, **({"ttsim_mem_channel": o.chan} if o.chan else {})) for a in ps], deps)
                            deps = [key]
                        continue
                g.add((o.nid, t), f"{o.name}_t{t}", attrs, deps)
        write_graph(str(d / f"step{tokens}"), g.nodes, NPUS)
    g, prev = Graph(), []
    layers = sorted({o.layer for o in ops.values() if o.layer >= 0 and not o.comm})
    for lay in layers:
        for name, attrs in sfpu_ops(pt, lay, kc, cpc, mhz):
            g.add(name, name, attrs, prev)
            prev = [name]
    write_graph(str(d / "sfpu"), g.nodes, NPUS)
    comps = sum(1 for o in ops.values() if not o.comm and (n := ref_name(pt, o.name)) and n in mm)
    return dict(counts=+counts, layers=layers, comps=comps)


def topo(ops):
    indeg = {n: sum(d in ops for d in o.deps) for n, o in ops.items()}
    users = defaultdict(list)
    for n, o in ops.items():
        for dd in o.deps:
            users[dd].append(n)
    ready, out = sorted(n for n, k in indeg.items() if k == 0), []
    while ready:
        n = ready.pop(0)
        out.append(ops[n])
        for v in users[n]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    return out


def ref_name(pt, name):
    if name == "dsv4_lm_head" or re.match(r"dsv4_lm_head_c\d+$", name):
        return "lm_head"
    m = re.match(r"dsv4_l(\d+)_(.+)", name)
    if not m:
        return None
    key = next(k for k in pt["types"][pt["layers"][m.group(1)]] if k.split("@")[0] == m.group(2))
    return key.replace("@", "_")


def prefill(sc, d, noc, kc, cpc):
    mhz, sample = sc["mhz"], sc["sample"]
    T.use_sip("tzr6")
    T.CYC_MHZ = mhz
    rows = list(csv.DictReader(open(PF.CYC / sc["cycle_file"])))
    have = {r["op"] for r in rows if r["model"] == sc["cycle_model"] and int(r["u"]) == sample and r["kind"] == "op"
            and r["case"] == "base"}
    spec_file = PF.CYC / ("ops_pf_ep24.json" if sc["model"] == "pf_ep24cp" else "ops_pf.json")
    pt = json.load(open(spec_file))[sc["model"]][str(sample)]
    mm = shapes(sc["cycle_model"], sample, mhz)
    wl, u = sc["noc"]
    g, counts, prev = Graph(), Counter(), []

    def step(name, attrs):
        nonlocal prev
        g.add(name, name, attrs, prev)
        prev = [name]

    def comm(name, ph):
        r = noc.get((wl, u, ph))
        if r is not None:
            counts[ph] += 1
            step(name, comm_attrs(r["drain_ns"]))
    if sc["model"] == "pf_layer":
        comm("dsv4_pp_recv", "pp_recv")
    layers = sorted(map(int, pt["layers"]))[:sc["layers"]]
    for lay in layers:
        comm(f"dsv4_l{lay}_moe_a2a_dispatch", "dispatch")
        for key in pt["types"][pt["layers"][str(lay)]]:
            if key in have:
                name = f"dsv4_l{lay}_{key}"
                chunks = staged(name, mm[key.replace("@", "_")], pt["ops"].get(key), mhz)
                for c, (dma, ps) in enumerate(chunks):
                    if dma is not None:
                        step(f"{name}_dma" + (f"_c{c}" if len(chunks) > 1 else ""), [dma])
                    step(name, ps)
        for name, attrs in sfpu_ops(pt, lay, kc, cpc, mhz):
            step(name, attrs)
        comm(f"dsv4_l{lay}_moe_a2a_combine", "combine")
    if sc["model"] == "pf_layer":
        comm("dsv4_pp_send", "pp_send")
    write_graph(str(d / "chain"), g.nodes, NPUS)
    return dict(counts=+counts, layers=layers)


def run(d, tag, mhz):
    d = Path(d).resolve()
    hub = os.environ.get("HBM_HUB", "configs/trizor/cluster/neo_cluster.yaml")
    cfg = dict(SYSTEM, **{"tt-cosim-aiclk-mhz": mhz, "tt-cosim-timeline": str(d / f"timeline_{tag}.csv"),
                          "tt-cosim-hbm-hub": hub})
    sys_path = d / f"system_{tag}.json"
    sys_path.write_text(json.dumps(cfg, indent=4))
    wl_prefix = str(d / tag)
    remote = str((ROOT / "examples/remote_memory/analytical/no_memory_expansion.json").resolve())
    network = str((ROOT / "examples/network/analytical/Ring_4npus.yml").resolve())
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    r = subprocess.run([str(BIN.resolve()), f"--workload-configuration={wl_prefix}",
                        f"--system-configuration={sys_path}",
                        f"--remote-memory-configuration={remote}",
                        f"--network-configuration={network}"],
                       cwd=str(d), env=env, capture_output=True, text=True)
    (d / f"run_{tag}.txt").write_text(r.stdout + r.stderr)
    ends = [int(w) for w in re.findall(r"sys\[\d+\] finished, (\d+) cycles", r.stdout + r.stderr)]
    if r.returncode or not ends:
        sys.exit(f"step_util: {tag} failed (exit {r.returncode}); see {d / f'run_{tag}.txt'}")
    return max(ends), [x for x in csv.DictReader(open(d / f"timeline_{tag}.csv")) if x["rank"] == "0"]


def merge(lines, strip):
    """Timeline lines as ops: an op's pieces (_p<i>) together, names without `strip`."""
    ops = {}
    for x in lines:
        name = re.sub(r"_p\d+$", "", x["name"])
        name = re.sub(strip + "$", "", name) if strip else name
        o = ops.setdefault(name, dict(name=name, op=re.sub(r"(--matmul|--eltwise) ", "", x["op"]),
                                      start_ns=int(x["start_ns"]), end_ns=0, clocks=0, busy=0, hbm_bytes=0, l1_bytes=0))
        o["start_ns"] = min(o["start_ns"], int(x["start_ns"]))
        o["end_ns"] = max(o["end_ns"], int(x["end_ns"]))
        for k in ("clocks", "busy", "hbm_bytes", "l1_bytes"):
            o[k] += int(x[k])
    return list(ops.values())


def kind(o):
    if o["op"] == "replay":
        return "topk" if o["name"].endswith("_topk_sfpu") else "dma" if re.search(r"_dma(_c\d+)?$", o["name"]) else "comm"
    return "sfpu" if o["name"].endswith("_sfpu") else "matmul"


def scenario(sc, out):
    d = Path(out).resolve() / sc["tab"].replace(" ", "_")
    d.mkdir(parents=True, exist_ok=True)
    noc, kc, cpc, mhz = S.load_noc(NOC), S.kernel_cycles(), S.topk_cpc(), sc["mhz"]
    if sc["kind"] == "decode":
        meta = decode(sc, d, noc, kc, cpc)
        end2, _ = run(d, "step2", mhz)
        end3, tl = run(d, "step3", mhz)
        _, sl = run(d, "sfpu", mhz)
        step = end3 - end2
        tok = merge([x for x in tl if re.search(r"_t2(_p\d+)?$", x["name"])], "_t2")
        t0 = min(o["start_ns"] for o in tok)
        for o in tok:
            o["start_ns"] -= t0
            o["end_ns"] -= t0
        if sum(kind(o) == "matmul" for o in tok) != meta["comps"]:
            sys.exit(f"step_util: {sc['tab']}: {sum(kind(o) == 'matmul' for o in tok)} of {meta['comps']} matmuls")
        sf = merge(sl, "")
        ends = defaultdict(float)
        for o in tok:
            m = re.match(r"dsv4_l(\d+)_", o["name"])
            if m and kind(o) == "matmul":
                ends[int(m.group(1))] = max(ends[int(m.group(1))], o["end_ns"])
        cursor = {}
        for o in sf:              # as the sheet places them: from the layer's last matmul, one after another
            lay = int(re.match(r"dsv4_l(\d+)_", o["name"]).group(1))
            dur = o["end_ns"] - o["start_ns"]
            o["start_ns"] = cursor.get(lay, ends[lay])
            o["end_ns"] = cursor[lay] = o["start_ns"] + dur
        ops = tok + sf
        base = float(next(r for r in csv.DictReader(open(STATES)) if r["point"] == POINT[sc["tab"]])["step_us"]) * 1e3
    else:
        meta = prefill(sc, d, noc, kc, cpc)
        step, tl = run(d, "chain", mhz)
        ops = merge(tl, "")
        nb = X.raw_noc_bytes(NOC)
        base = max(r[5] for r in X.prefill_rows(sc, noc, nb, kc, cpc))
    ops.sort(key=lambda o: (o["start_ns"], o["end_ns"], o["name"]))
    for o in ops:
        o["kind"] = kind(o)
        if o["kind"] == "topk":
            o["busy"] = round((o["end_ns"] - o["start_ns"]) * mhz / 1000)
        elif o["kind"] == "dma":
            o["hbm_bytes"] = o["l1_bytes"] = DMA_BYTES[o["name"]]
    clk = step * mhz / 1000
    tot = lambda k, kinds: sum(o[k] for o in ops if o["kind"] in kinds)  # noqa: E731
    wl, u = (S.NOC_WL[sc["model"]], sc["users"]) if sc["kind"] == "decode" else sc["noc"]
    point = POINT[sc["tab"]]
    row = dict(state=sc["state"], workload_regime=REGIME[sc["state"]], scenario=SCENARIO[point],
               aiclk_ghz=f"{mhz / 1000:.2f}", step_increase_pct=round(100 * (step / base - 1), 1),
               hbm_pct=round(100 * tot("hbm_bytes", ("matmul", "dma")) * T.CORES / (step * 1e-9 * PF.HBM_SIP), 1),
               l1_pct=round(100 * tot("l1_bytes", ("matmul", "sfpu", "dma")) / (clk * U.PORT_B_PER_CLK), 1),
               fpu_pct=round(100 * tot("busy", ("matmul",)) / clk, 1),
               sfpu_pct=round(100 * tot("busy", ("sfpu", "topk")) / clk, 1),
               noc_pct=f"{S.noc_step(noc, wl, u, meta['counts'], step)['noc_mean_pct']:.2f}",
               point=point, step_us=round(step / 1e3, 3), step_model_us=round(base / 1e3, 3),
               comm_phases=" ".join(f"{k}x{v}" for k, v in sorted(meta["counts"].items())))
    with open(d / "util.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
        w.writeheader()
        w.writerow(row)
    with open(d / "ops.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["name", "kind", "op", "start_ns", "end_ns", "clocks", "busy", "hbm_bytes",
                                           "l1_bytes"], lineterminator="\n")
        w.writeheader()
        w.writerows({k: o[k] for k in w.fieldnames} for o in ops)
    print(sc["tab"], ",".join(f"{k}={v}" for k, v in row.items()), flush=True)


def table(out, path):
    rows = []
    for sc in X.SCENARIOS:
        f = Path(out) / sc["tab"].replace(" ", "_") / "util.csv"
        if f.exists():
            rows.append(next(csv.DictReader(open(f))))
    keys = ["state", "workload_regime", "scenario", "aiclk_ghz", "step_increase_pct", "hbm_pct", "l1_pct", "fpu_pct",
            "sfpu_pct", "noc_pct"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n", extrasaction="ignore",
                            quoting=csv.QUOTE_NONNUMERIC)
        w.writeheader()
        w.writerows(rows)


def main(argv):
    global STAGE
    if argv and argv[0] == "--stage":
        STAGE, argv = True, argv[1:]
    if not argv:
        sys.exit("usage: step_util.py [--stage] <out dir> [<tab> ...]  |  step_util.py --table <out dir> <util.csv>")
    if argv[0] == "--table":
        return table(argv[1], argv[2])
    out, tabs = argv[0], argv[1:] or [sc["tab"] for sc in X.SCENARIOS]
    for sc in X.SCENARIOS:
        if sc["tab"] in tabs:
            scenario(sc, out)


if __name__ == "__main__":
    main(sys.argv[1:])
