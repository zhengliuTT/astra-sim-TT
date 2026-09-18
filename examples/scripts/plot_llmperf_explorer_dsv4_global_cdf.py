#!/usr/bin/env python3
"""DeepSeek V4 Pro SKU comparison under global_cdf only (commit b5c78fc8f7)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "examples/results"
OUT = RES / "llmperf_explorer_dsv4_global_cdf_2x2_4x1_4x2.png"

SKUS = {
    "TZR2-144NEO-1.5GHz-196TOPS-32GB-3TBs-12HBM-6MB-4K2": ("144 NEO, 864 MB", "#ff7f0e"),
    "TZR2-96NEO-1.5GHz-196TOPS-32GB-3TBs-12HBM-30MB-2K2": ("96 NEO, 2880 MB", "#6b8e23"),
}

PANELS = [
    ("2×2, 256 chips", "llmperf_explorer_2x2_L128k_impl_gcdf.csv"),
    ("4×1, 256 chips", "llmperf_explorer_4x1_L128k_deepseek_v4_pro_impl_gcdf.csv"),
    ("4×2, 512 chips", "llmperf_explorer_4x2_L128k_deepseek_v4_pro_impl_gcdf.csv"),
]


def load(name):
    out = {k: [] for k in SKUS}
    with (RES / name).open() as f:
        for r in csv.DictReader(f):
            if r["config"] in out:
                out[r["config"]].append((
                    int(r["batch"]), float(r["user_impl"]), float(r["sip_impl"]),
                    r.get("mode", ""),
                ))
    return {k: sorted(v) for k, v in out.items()}


def main() -> int:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.4), dpi=140, sharey=True)
    for i, (ax, (panel, fname)) in enumerate(zip(axes, PANELS)):
        run = load(fname)
        for sku, (short, color) in SKUS.items():
            pts = run[sku]
            ax.plot(
                [p[1] for p in pts], [p[2] for p in pts],
                color=color, marker="o", linewidth=2, markersize=6,
                label=short if i == 0 else None,
            )
        ax.set_title(panel, fontsize=11)
        ax.set_xlabel("Interactivity (tok/s/user, Impl)")
        ax.grid(True, color="#eceff3")
    axes[0].set_ylabel("Throughput per SiP (tok/s/SiP, Impl)")
    axes[0].legend(fontsize=8, loc="upper right", frameon=False)
    fig.suptitle(
        "DeepSeek V4 Pro, L=128K, B=1\u219264, global_cdf routing (b5c78fc8f7)\n"
        "144 NEO / 864 MB vs 96 NEO / 2880 MB — no shard_zipf",
        fontsize=12, y=1.04,
    )
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
