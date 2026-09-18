#!/usr/bin/env python3
"""Replicate the llm_perf explorer 2x2 / L=128K aggregate-throughput Pareto.

Matches perf_explorer: parallelism search via best_for_IL, Impl axes,
256 chips (galaxies_needed * 32), k2x 712.5 GB/s.

    LLM_PERF_BACKEND=python LLM_PERF_ALLOW_PYTHON_IR=1 \\
      PYTHONPATH=<llm_perf>/src:<llm_perf>/scripts:<llm_perf>/perf_explorer/scripts \\
      python3 examples/scripts/plot_llmperf_explorer_2x2_128k.py
"""
from __future__ import annotations

import csv
import functools
import inspect
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LLM_PERF = Path(os.environ.get("LLM_PERF_ROOT", "/home/zhengliu/llm_perf-ae42de"))
for p in (LLM_PERF / "src", LLM_PERF / "scripts", LLM_PERF / "perf_explorer" / "scripts"):
    sys.path.insert(0, str(p))

os.environ.setdefault("LLM_PERF_ALLOW_PYTHON_IR", "1")
os.environ.setdefault("LLM_PERF_BACKEND", "python")
# What perf_explorer/scripts/run_queue_worker.sh exports for the grid sweeps.
# The shard_zipf default renormalizes within each tier, so the distinct-expert
# total moves with the hot/cold boundary and inverts the SRAM axis.
os.environ.setdefault("LLM_PERF_EXPERT_ROUTING_MODEL", "global_cdf")

import run_sweep_best_latency as rs  # noqa: E402
from llm_perf import load_model_spec  # noqa: E402
from llm_perf.backend import set_backend  # noqa: E402
from llm_perf.config import impl_fraction_for_batch  # noqa: E402
from llm_perf.ir.validation import clear_ir_cache  # noqa: E402
from qsr_tzr_hw_variants import make_hw, sram_budget_for  # noqa: E402

_model_env = os.environ.get("MODEL", "deepseek_v4_pro")
_model_path = Path(_model_env)
MODEL = _model_path if _model_path.suffix == ".json" else (
    LLM_PERF / f"configs/models/{_model_env}.json"
)
MODEL_NAME = MODEL.stem
STAGE = os.environ.get("STAGE", "2x2")
L = 131072
BATCHES = [1, 2, 4, 8, 16, 32, 64]
ETH_K2X = (712.50, 167.0)
DEVICES_PER_GALAXY = 32
OUT = REPO / (
    f"examples/results/llmperf_explorer_{STAGE}_L128k_{MODEL_NAME}_impl"
    f"{os.environ.get('OUT_TAG', '')}.png"
)

# Screenshot SKUs: 144NEO 6MB (28312 TOPS) vs 96NEO 30MB QSR4 (18874 TOPS).
CONFIGS = [
    dict(
        name="TZR2-144NEO-1.5GHz-196TOPS-32GB-3TBs-12HBM-6MB-4K2",
        color="#ff7f0e",
        tops=28312,
        dram_bw=36864,
        dram_cap=384,
        sram=864,
        neo=144,
    ),
    dict(
        name="TZR2-96NEO-1.5GHz-196TOPS-32GB-3TBs-12HBM-30MB-2K2",
        color="#bcbd22",
        tops=18874,
        dram_bw=36864,
        dram_cap=384,
        sram=2880,
        neo=96,
    ),
]

_EVAL = rs.evaluate_config
_CFG = None


def _eval_batched(*a, batch_size=None, **kw):
    try:
        return _EVAL(*a, batch_size=batch_size, **kw)
    except RuntimeError as e:
        if "Token-routing validation failed" in str(e):
            raise ValueError("inexpressible batched config") from e
        raise


def _spec(c: dict) -> str:
    sram_bw = c["neo"] * 4 * 256 * 1.5e9 / 1e9 / 1024
    return (
        f"{c['tops']} TOPS, {c['dram_bw']/1000:.2f} TB/s, {c['dram_cap']:.0f} GB, "
        f"{c['sram']:.0f} MB SRAM, 712.50 GB/s @ 167 ns, "
        f"{c['neo']} NEO clusters @ 1.5 GHz ({sram_bw:.1f} TB/s SRAM BW)"
    )


def _job(task):
    label, hw, sram_budget, B = task
    set_backend("python")
    os.chdir(LLM_PERF)
    clear_ir_cache()
    cfg = load_model_spec(str(MODEL))
    rs.DEFAULT_HW = hw
    rs.evaluate_config = (
        _EVAL if B == 1 else functools.partial(_eval_batched, batch_size=B)
    )
    rows = []

    def collect(cand, result):
        if cand["stage_shape"] != STAGE:
            return
        impl = impl_fraction_for_batch(B)
        agg = cand["Effective Agg t/s"]
        chips = cand["galaxies_needed"] * DEVICES_PER_GALAXY
        rows.append({
            "agg": agg,
            "user_impl": (cand["t/s/u"] / B) * impl,
            "sip_impl": agg * impl / chips,
            "chips": chips,
            "depth": cand.get("total_stages") or cand.get("n_pipeline_stages"),
            "mode": cand["expert_execution_mode"],
            "par": (
                f"CP{cand['CP']} TPa{cand['TP attn']} TPe{cand['TP expert']} "
                f"TPs{cand['TP shared']} EP{cand['EP']} {cand['expert_execution_mode']} "
                f"kv:{cand['kv_cache_mode']}"
            ),
        })

    try:
        rs.best_for_IL(cfg, L, [STAGE], max_sram_mb=sram_budget, sink=collect)
    finally:
        rs.evaluate_config = _EVAL
    if not rows:
        return label, B, None
    best = max(rows, key=lambda r: r["agg"])
    best["n_cand"] = len(rows)
    return label, B, best


def main() -> int:
    set_backend("python")
    os.chdir(LLM_PERF)
    tasks = []
    for c in CONFIGS:
        # neo_clk_hz became a parameter after the grid sweep; older revisions
        # hold it at the same 1.5 GHz constant.
        kw = dict(neo_clusters=c["neo"])
        if "neo_clk_hz" in inspect.signature(make_hw).parameters:
            kw["neo_clk_hz"] = 1.5e9
        hw = make_hw(
            c["tops"], c["dram_bw"], c["dram_cap"], c["sram"], ETH_K2X, **kw
        )
        budget = sram_budget_for(hw)
        print(f"{c['name']}: SRAM budget {budget:.1f} MB, "
              f"peak={hw['peak_tflops']}", flush=True)
        for b in BATCHES:
            tasks.append((c["name"], hw, budget, b))

    workers = min(int(os.environ.get("WORKERS", "8")), len(tasks))
    print(f"{STAGE} L={L}  {len(tasks)} points  workers={workers}", flush=True)
    if workers > 1:
        with Pool(workers) as pool:
            results = pool.map(_job, tasks)
    else:
        results = [_job(t) for t in tasks]

    by = {c["name"]: [] for c in CONFIGS}
    for label, b, best in results:
        if best is None:
            print(f"  FAIL {label} B={b}", flush=True)
            continue
        rec = {"batch": b, **best}
        by[label].append(rec)
        print(
            f"  {label[:24]:24s} B={b:3d}  "
            f"Impl {best['user_impl']:.0f} t/s/u  {best['sip_impl']:.0f} t/s/SiP  "
            f"chips={best['chips']}  {best['par']}  n={best['n_cand']}",
            flush=True,
        )

    csv_path = OUT.with_suffix(".csv")
    rows_out = []
    for c in CONFIGS:
        for r in sorted(by[c["name"]], key=lambda x: x["batch"]):
            rows_out.append({"config": c["name"], **r})
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    chips = rows_out[0]["chips"]
    depth = load_model_spec(str(MODEL)).n_layers
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"wrote {csv_path} (matplotlib missing; plot separately)", flush=True)
        (OUT.with_suffix(".json")).write_text(json.dumps(rows_out, indent=2) + "\n")
        return 0
    fig, ax = plt.subplots(figsize=(11.2, 6.4), dpi=140)
    for c in CONFIGS:
        pts = sorted(by[c["name"]], key=lambda x: x["batch"])
        ax.plot(
            [p["user_impl"] for p in pts],
            [p["sip_impl"] for p in pts],
            color=c["color"], marker="o", linewidth=2, markersize=6,
            label=f"{c['name']}  ({_spec(c)})",
        )
    ax.set_xlabel("Interactivity (tok/s/user)", fontsize=12)
    ax.set_ylabel("Throughput per SiP (tok/s/SiP)", fontsize=12)
    ax.set_title(
        f"TT {MODEL_NAME}: {chips} chips, 1 layer / {STAGE} chips ({STAGE}), "
        f"L = 128K, B = 1 → 64 "
        f"(concurrent users = B × {depth}), parallelism re-optimized per point "
        f"for aggregate throughput",
        fontsize=10, pad=12,
    )
    ax.set_xlim(0, 4000)
    ax.set_ylim(0, 7000)
    ax.grid(True, color="#eceff3")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.14),
        fontsize=6.5, frameon=False, handlelength=2.5,
    )
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    print(f"wrote {OUT} and {csv_path}", flush=True)
    (OUT.with_suffix(".json")).write_text(json.dumps(rows_out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
