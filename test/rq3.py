"""
stability_rq3.py  —  RQ3: Training Stability & Failure Mode Analysis
---------------------------------------------------------------------
Detects failure modes per method and plots win rate (incl. ties)
across dataset sizes. Single-column width, academic white style.
"""

import json
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch

# ── EDIT THESE ──────────────────────────────────────────────
RESULTS_JSON = "result.json"
# ────────────────────────────────────────────────────────────

BASE_PARITY = 0.5

# DPO → ORPO → KTO order, matching RQ1/RQ2
METHOD_SIZES = {
    "DPO":  ["1k", "5k", "10k"],
    "ORPO": ["1k", "5k", "10k"],
    "KTO":  ["2k", "10k", "20k"],
}

METHOD_ORDER = ["DPO", "ORPO", "KTO"]

# ── Academic style ───────────────────────────────────────────
SINGLE_COL_W = 3.5
DPI          = 300
BG           = "white"

COLORS = {"DPO": "#2166ac", "ORPO": "#d6604d", "KTO": "#4dac26"}
LINES  = {"DPO": "-",       "ORPO": "--",       "KTO": "-."}
MARKERS= {"DPO": "o",       "ORPO": "s",        "KTO": "^"}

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
})

# ── Helpers ──────────────────────────────────────────────────

def detect_flags(win_rates: list, sizes: list) -> list:
    flags = []

    for wr, size in zip(win_rates, sizes):
        if wr < BASE_PARITY:
            flags.append(f"collapse@{size}")

    if all(win_rates[i] > win_rates[i + 1] for i in range(len(win_rates) - 1)):
        flags.append("regression")

    if len(win_rates) >= 3:
        peak_idx = win_rates.index(max(win_rates))
        if peak_idx < len(win_rates) - 1 and win_rates[-1] < win_rates[peak_idx]:
            flags.append(f"over-opt.@{sizes[peak_idx]}")

    for i in range(1, len(win_rates) - 1):
        if win_rates[i] < win_rates[i - 1] and win_rates[i] < win_rates[i + 1]:
            flags.append(f"non-monotonic@{sizes[i]}")

    if not flags:
        flags.append("stable")

    return flags


# ── Load data ────────────────────────────────────────────────

with open(RESULTS_JSON) as f:
    results = json.load(f)["results"]

print("── Failure Mode Analysis ────────────────────────────────────")
rows = []

for method in METHOD_ORDER:
    sizes = METHOD_SIZES[method]
    win_rates = []
    for size in sizes:
        key = f"{method}_{size}"
        if key in results:
            win_rates.append(results[key]["win_rate_incl_ties"])
        else:
            print(f"  WARNING: {key} not found in results.json")
            win_rates.append(None)

    if None in win_rates:
        continue

    flags  = detect_flags(win_rates, sizes)
    deltas = [round(wr - BASE_PARITY, 4) for wr in win_rates]

    print(f"\n{method}:")
    for size, wr, delta in zip(sizes, win_rates, deltas):
        status = "above base" if wr >= BASE_PARITY else "below base"
        print(f"  {method}_{size:5s} | win_rate={wr:.4f} | Δ={delta:+.4f} | {status}")
    print(f"  Flags: {', '.join(flags)}")

    rows.append({
        "Method":     method,
        "Sizes":      sizes,
        "Win Rates":  win_rates,
        "Deltas":     deltas,
        "Flags":      flags,
        "Flags_str":  ", ".join(flags),
        "Stable":     "stable" in flags,
    })

# ── Save CSV ─────────────────────────────────────────────────

summary_rows = []
for row in rows:
    summary_rows.append({
        "Method": row["Method"],
        "Flags":  row["Flags_str"],
        "Stable": row["Stable"],
        **{f"WR_{s}": wr for s, wr in zip(row["Sizes"], row["Win Rates"])},
        **{f"Δ_{s}":  d  for s, d  in zip(row["Sizes"], row["Deltas"])},
    })

df = pd.DataFrame(summary_rows)
df.to_csv("stability_results.csv", index=False)
print("\nSaved to stability_results.csv")

# ── Plot — one panel per method, stacked vertically ──────────
# Stacking vertically keeps each panel at single-column width.
n = len(rows)
fig, axes = plt.subplots(n, 1, figsize=(SINGLE_COL_W, 2.4 * n))
fig.patch.set_facecolor(BG)

if n == 1:
    axes = [axes]

for ax, row in zip(axes, rows):
    method    = row["Method"]
    sizes     = row["Sizes"]
    win_rates = row["Win Rates"]
    flags     = row["Flags"]
    color     = COLORS[method]

    ax.set_facecolor(BG)

    x = list(range(len(sizes)))

    # Parity baseline
    ax.axhline(y=BASE_PARITY, color="#888888", linestyle=(0, (4, 3)),
               linewidth=0.8, zorder=2, label="Base parity (0.50)")

    # Win rate line
    ax.plot(x, win_rates,
            color=color, linestyle=LINES[method],
            marker=MARKERS[method], markersize=5,
            markeredgecolor="black", markeredgewidth=0.5,
            linewidth=1.2, zorder=4, label=method)

    # Shade above / below parity
    ax.fill_between(x, BASE_PARITY, win_rates,
                    where=[wr >= BASE_PARITY for wr in win_rates],
                    alpha=0.12, color=color, zorder=3)
    ax.fill_between(x, BASE_PARITY, win_rates,
                    where=[wr < BASE_PARITY for wr in win_rates],
                    alpha=0.12, color="#cc3333", zorder=3)

    # Point annotations — alternate above/below
    for i, (size, wr) in enumerate(zip(sizes, win_rates)):
        offset = 6 if i % 2 == 0 else -10
        va     = "bottom" if offset > 0 else "top"
        ax.annotate(f"{wr:.3f}", (i, wr),
                    textcoords="offset points", xytext=(0, offset),
                    ha="center", va=va, fontsize=6,
                    color=color, fontfamily="serif")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{method}_{s}" for s in sizes],
                       rotation=20, ha="right", fontsize=6.5)
    ax.set_ylabel("Win rate (incl. ties)", fontsize=7, labelpad=4)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))

    # Method label inside panel (top-left)
    ax.text(0.02, 0.96, method, transform=ax.transAxes,
            fontsize=8, fontweight="bold", va="top", ha="left",
            color=color, fontfamily="serif")

    # Flags box (bottom-right)
    flag_lines = "\n".join(flags)
    flag_color = "#555555" if flags == ["stable"] else "#8b1a1a"
    ax.text(0.98, 0.04, flag_lines,
            transform=ax.transAxes,
            fontsize=5.5, va="bottom", ha="right",
            color=flag_color, fontfamily="serif", style="italic",
            bbox=dict(boxstyle="round,pad=0.3",
                      facecolor="#f5f5f5", edgecolor="#cccccc",
                      linewidth=0.5))

    ax.legend(loc="upper right", fontsize=6, frameon=True,
              edgecolor="#aaaaaa")

# ── Shared title ─────────────────────────────────────────────
fig.suptitle(
    "Figure 3. RQ3: Training stability and failure mode analysis",
    fontsize=8, fontweight="bold", y=1.01, fontfamily="serif",
)

plt.tight_layout()
fig.savefig("stability_plot.png", dpi=DPI, bbox_inches="tight", facecolor=BG)
print("Saved to stability_plot.png")
plt.show()