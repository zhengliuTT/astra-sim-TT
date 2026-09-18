#!/usr/bin/env python3
"""Plot our 2x2 / L=128K sweeps. The explorer-matching run is labeled reference*."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "examples/results"
OUT = RES / "llmperf_explorer_2x2_L128k_vs_reference.png"

SKUS = {
    "TZR2-144NEO-1.5GHz-196TOPS-32GB-3TBs-12HBM-6MB-4K2": ("144 NEO, 864 MB", "#ff7f0e"),
    "TZR2-96NEO-1.5GHz-196TOPS-32GB-3TBs-12HBM-30MB-2K2": ("96 NEO, 2880 MB", "#6b8e23"),
}

# First entry is the explorer-matching setting (global_cdf on ae42de).
RUNS = [
    ("_gcdf", "reference*", "-", "o", 2.0),
    ("_prefix6_gcdf", "pre-fix-6 + global_cdf", "--", "s", 1.4),
    ("", "ae42de + shard_zipf (default)", ":", "^", 1.4),
]


def load_run(tag):
    out = {k: [] for k in SKUS}
    with (RES / f"llmperf_explorer_2x2_L128k_impl{tag}.csv").open() as f:
        for r in csv.DictReader(f):
            if r["config"] in out:
                out[r["config"]].append((
                    int(r["batch"]), float(r["user_impl"]), float(r["sip_impl"])
                ))
    return {k: sorted(v) for k, v in out.items()}


def main() -> int:
    fig, ax = plt.subplots(figsize=(10.5, 6.6), dpi=140)

    for tag, desc, ls, marker, lw in RUNS:
        run = load_run(tag)
        for sku, (short, color) in SKUS.items():
            pts = run[sku]
            ax.plot(
                [p[1] for p in pts], [p[2] for p in pts], color=color,
                linestyle=ls, marker=marker, markersize=6 if tag == "_gcdf" else 4,
                linewidth=lw, alpha=0.9, label=f"{desc} — {short}",
            )

    ax.set_xlabel("Interactivity (tok/s/user, Impl)")
    ax.set_ylabel("Throughput per SiP (tok/s/SiP, Impl)")
    ax.set_title(
        "DeepSeek V4 Pro, 2\u00d72 stage, L = 128K, B = 1\u219264, 256 chips\n"
        "our sweep; reference* uses the explorer routing model (global_cdf)",
        fontsize=11,
    )
    ax.grid(True, color="#eceff3")
    ax.legend(fontsize=7.5, loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
