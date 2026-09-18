#!/usr/bin/env python3
"""DeepSeek V4 Pro: same model, routing-model comparison on 4x1 and 4x2."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "examples/results"
OUT = RES / "llmperf_explorer_4x1_4x2_L128k_deepseek_v4_pro_routing.png"

SKUS = {
    "TZR2-144NEO-1.5GHz-196TOPS-32GB-3TBs-12HBM-6MB-4K2": ("144 NEO, 864 MB", "#ff7f0e"),
    "TZR2-96NEO-1.5GHz-196TOPS-32GB-3TBs-12HBM-30MB-2K2": ("96 NEO, 2880 MB", "#6b8e23"),
}

PANELS = [
    (
        "4×1, 256 chips",
        [
            ("llmperf_explorer_4x1_L128k_deepseek_v4_pro_impl_gcdf.csv",
             "reference* (global_cdf)", "-", "o", 2.0),
            ("llmperf_explorer_4x1_L128k_deepseek_v4_pro_impl.csv",
             "shard_zipf", ":", "^", 1.4),
        ],
    ),
    (
        "4×2, 512 chips",
        [
            ("llmperf_explorer_4x2_L128k_deepseek_v4_pro_impl_gcdf.csv",
             "reference* (global_cdf)", "-", "o", 2.0),
            ("llmperf_explorer_4x2_L128k_deepseek_v4_pro_impl.csv",
             "shard_zipf", ":", "^", 1.4),
        ],
    ),
]


def load(name):
    out = {k: [] for k in SKUS}
    with (RES / name).open() as f:
        for r in csv.DictReader(f):
            if r["config"] in out:
                out[r["config"]].append((
                    int(r["batch"]), float(r["user_impl"]), float(r["sip_impl"]),
                ))
    return {k: sorted(v) for k, v in out.items()}


def main() -> int:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=140, sharey=True)
    for ax, (panel, runs) in zip(axes, PANELS):
        for fname, desc, ls, marker, lw in runs:
            run = load(fname)
            for sku, (short, color) in SKUS.items():
                pts = run[sku]
                ax.plot(
                    [p[1] for p in pts], [p[2] for p in pts], color=color,
                    linestyle=ls, marker=marker, markersize=6, linewidth=lw,
                    alpha=0.9, label=f"{desc} — {short}",
                )
        ax.set_title(panel, fontsize=11)
        ax.set_xlabel("Interactivity (tok/s/user, Impl)")
        ax.grid(True, color="#eceff3")
    axes[0].set_ylabel("Throughput per SiP (tok/s/SiP, Impl)")
    axes[0].legend(fontsize=7.5, loc="upper right", frameon=False)
    fig.suptitle(
        "DeepSeek V4 Pro, L=128K, B=1\u219264 — same SKUs, only routing model changes",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
