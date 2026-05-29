"""
plot_win_rates.py  —  RQ2: Data Efficiency
-------------------------------------------
Aligns x-axis so all methods see equivalent training examples:

  x-point │ DPO/ORPO key │ KTO key │ total training examples
  ────────┼──────────────┼─────────┼───────────────────────
     1k   │   _1k pairs  │  _2k    │  2k
     5k   │   _5k pairs  │  _10k   │  10k
    10k   │   _10k pairs │  _20k   │  20k

KTO _5k and _1k are intentionally excluded — they have no
DPO/ORPO counterpart at matched example counts.
"""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────

RESULTS_FILE = "result.json"
OUTPUT_FILE  = "win_rates_rq2.png"

METRIC       = "win_rate_incl_ties"
METRIC_LABEL = "Win rate incl. ties (%)"

KEY_MAP = {
    "DPO":  ["1k",  "5k",  "10k"],
    "ORPO": ["1k",  "5k",  "10k"],
    "KTO":  ["2k",  "10k", "20k"],
}

EXAMPLES_PER_PAIR = {"DPO": 2, "ORPO": 2, "KTO": 1}

X_LABELS = [
    "2k ex.\n(1k / 2k pairs)",
    "10k ex.\n(5k / 10k pairs)",
    "20k ex.\n(10k / 20k pairs)",
]

# Colorblind-friendly palette (print-safe)
ALGO_COLOURS = {"DPO": "#2166ac", "ORPO": "#d6604d", "KTO": "#4dac26"}
ALGO_MARKERS = {"DPO": "o",       "ORPO": "s",        "KTO": "^"}
ALGO_LINES   = {"DPO": "-",       "ORPO": "--",        "KTO": "-."}
ALGO_MS      = {"DPO": 5,         "ORPO": 5,           "KTO": 5}

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_results(path):
    p = Path(path)
    if not p.exists():
        sys.exit(f"[ERROR] '{path}' not found.")
    with p.open() as f:
        raw = json.load(f)
    return raw.get("results", raw)

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    results = load_results(RESULTS_FILE)

    # Single-column width for two-column paper
    SINGLE_COL_W = 3.5
    DPI          = 300
    BG           = "white"

    mpl.rcParams.update({
        "font.family":       "serif",
        "font.size":         8,
        "axes.titlesize":    8,
        "axes.labelsize":    8,
        "xtick.labelsize":   7,
        "ytick.labelsize":   7,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.color":        "#cccccc",
        "grid.linewidth":    0.4,
        "grid.linestyle":    "--",
        "axes.axisbelow":    True,
        "legend.fontsize":   7,
        "legend.framealpha": 1.0,
        "legend.edgecolor":  "#aaaaaa",
    })

    fig, ax = plt.subplots(figsize=(SINGLE_COL_W, 2.8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    x_vals = np.arange(len(X_LABELS), dtype=float)
    algos  = ["DPO", "ORPO", "KTO"]

    all_plotted_vals = []

    for algo in algos:
        colour = ALGO_COLOURS[algo]
        marker = ALGO_MARKERS[algo]
        ls     = ALGO_LINES[algo]
        ms     = ALGO_MS[algo]
        epp    = EXAMPLES_PER_PAIR[algo]
        keys   = KEY_MAP[algo]

        y_vals = []
        for k in keys:
            entry = results.get(f"{algo}_{k}")
            if entry is not None:
                val = entry[METRIC] * 100
                y_vals.append(val)
                all_plotted_vals.append(val)
            else:
                y_vals.append(np.nan)

        y_arr = np.array(y_vals)

        ax.plot(
            x_vals, y_arr,
            color=colour, marker=marker,
            linestyle=ls, linewidth=1.2,
            markersize=ms, markeredgecolor="black",
            markeredgewidth=0.5, zorder=4,
            label=f"{algo}  (×{epp} ex./pair)",
        )

        # Value annotations — alternate above/below to avoid overlap
        for i, (xi, yi) in enumerate(zip(x_vals, y_arr)):
            if not np.isnan(yi):
                offset = 6 if i % 2 == 0 else -10
                va     = "bottom" if offset > 0 else "top"
                ax.annotate(
                    f"{yi:.1f}%",
                    xy=(xi, yi), xytext=(0, offset),
                    textcoords="offset points",
                    ha="center", va=va,
                    fontsize=6, color=colour,
                    fontfamily="serif",
                )

    # ── Random baseline ───────────────────────────────────────────────────────
    ax.axhline(50, color="#888888", linewidth=0.8,
               linestyle=(0, (4, 3)), zorder=2,
               label="Random baseline (50%)")

    # ── Axes ──────────────────────────────────────────────────────────────────
    ax.set_xticks(x_vals)
    ax.set_xticklabels(X_LABELS, fontsize=6.5, linespacing=1.5)
    ax.set_xlim(-0.35, len(X_LABELS) - 0.65)

    ax.set_xlabel(
        "Training examples (DPO/ORPO pair count / KTO pair count)",
        fontsize=7, labelpad=6,
    )

    if all_plotted_vals:
        ymin = max(0.0,   min(all_plotted_vals) - 4)
        ymax = min(100.0, max(all_plotted_vals) + 8)
        ax.set_ylim(ymin, ymax)

    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_ylabel(METRIC_LABEL, fontsize=7, labelpad=6)

    # ── Legend ────────────────────────────────────────────────────────────────
    ax.legend(loc="upper left", fontsize=6, frameon=True)

    # ── Title ─────────────────────────────────────────────────────────────────
    fig.suptitle(
        "Figure 2. RQ2: Win rate vs. dataset size (data efficiency)",
        fontsize=8, fontweight="bold", y=1.02, fontfamily="serif",
    )

    # ── Footnote ──────────────────────────────────────────────────────────────
    fig.text(
        0.01, -0.04,
        "Note: DPO & ORPO consume 2 training examples per pair; KTO consumes 1. "
        "All methods see equivalent total examples at each x-point.",
        ha="left", va="top", fontsize=5.5,
        color="#555555", style="italic", fontfamily="serif",
        wrap=True,
    )

    plt.tight_layout()
    fig.savefig(OUTPUT_FILE, dpi=DPI, bbox_inches="tight", facecolor=BG)
    print(f"[✓] Saved → {OUTPUT_FILE}")
    plt.show()


if __name__ == "__main__":
    main()