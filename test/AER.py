import json
import wandb
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch
import matplotlib as mpl

# ── EDIT THESE ──────────────────────────────────────────────
WANDB_ENTITY = "sea-rod"
WANDB_PROJECT = "huggingface"
RESULTS_JSON = "result.json"
BASE_MODEL_KEY = "base_model"
# ────────────────────────────────────────────────────────────

RUN_MAP = {
    "DPO_1k":  "DPO_1k_v5",
    "DPO_5k":  "DPO_5k_v5",
    "DPO_10k": "DPO_10k_v5",
    "ORPO_1k":  "ORPO_1k_v5",
    "ORPO_5k":  "ORPO_5k_v5",
    "ORPO_10k": "ORPO_10k_v5",
    "KTO_2k":  "KTO_2k_v5",
    "KTO_10k": "KTO_10k_v5",
    "KTO_20k": "KTO_20k_v5",
}

# Display order: DPO (1k→10k), ORPO (1k→10k), KTO (2k→20k)
RUN_ORDER = [
    "DPO_1k", "DPO_5k", "DPO_10k",
    "ORPO_1k", "ORPO_5k", "ORPO_10k",
    "KTO_2k", "KTO_10k", "KTO_20k",
]

# 1. Load results.json
with open(RESULTS_JSON) as f:
    results = json.load(f)["results"]

# 2. Pull runtimes from W&B
api = wandb.Api()
runtime_map = {}

for key, run_name in RUN_MAP.items():
    try:
        runs = api.runs(
            f"{WANDB_ENTITY}/{WANDB_PROJECT}", filters={"display_name": run_name}
        )
        run = next(iter(runs))
        runtime_seconds = run.summary.get("_runtime")
        runtime_hours = runtime_seconds / 3600
        runtime_map[key] = runtime_hours
        print(f"{key}: {runtime_hours:.3f} GPU-hours")
    except Exception as e:
        print(f"Could not fetch {key}: {e}")
        runtime_map[key] = None

# 3. Compute AER
print("\n── AER Results ──────────────────────────────────")
rows = []
for key in RUN_ORDER:
    gpu_hours = runtime_map.get(key)
    if key not in results or gpu_hours is None:
        continue
    base_win_rate = results[key]["base_model_win_rate_pct"]
    win_rate = results[key]["your_model_win_rate_pct"]
    delta = win_rate - base_win_rate
    aer = delta / gpu_hours

    method, size = key.rsplit("_", 1)
    rows.append(
        {
            "Run": key,
            "Method": method,
            "Dataset": size,
            "Win Rate": round(win_rate, 4),
            "Base Model Win rate":round(base_win_rate,4),
            "Δ Win Rate": round(delta, 4),
            "GPU-Hours": round(gpu_hours, 3),
            "AER": round(aer, 4),
        }
    )
    print(
        f"{key:12s} | win_rate={win_rate:.4f} | Δ={delta:+.4f} | "
        f"GPU-hrs={gpu_hours:.3f} | AER={aer:.4f}"
    )

# 4. Save to CSV
df = pd.DataFrame(rows)
df.to_csv("aer_results.csv", index=False)
print("\nSaved to aer_results.csv")

# 5. Average AER by method (preserve DPO → ORPO → KTO order)
method_order = ["DPO", "ORPO", "KTO"]
avg_aer = (
    df.groupby("Method")["AER"]
    .mean()
    .reindex(method_order)
    .dropna()
)
print("\n── Average AER by Method ────────────────────────")
print(avg_aer.to_string())

# ── Academic style setup ─────────────────────────────────────
# Single-column width for two-column paper: 3.5 in wide, 300 dpi
SINGLE_COL_W = 3.5
DPI          = 300
BG           = "white"

COLORS = {"DPO": "#2166ac", "ORPO": "#d6604d", "KTO": "#4dac26"}
HATCH  = {"DPO": "",        "ORPO": "///",      "KTO": "..."}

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
    "lines.linewidth":   0.8,
})

legend_elements = [
    Patch(facecolor=COLORS[m], hatch=HATCH[m],
          edgecolor="black", linewidth=0.6, label=m)
    for m in method_order if m in COLORS
]

# ── Figure 1a: Average AER per method ───────────────────────
fig1, ax1 = plt.subplots(figsize=(SINGLE_COL_W, 2.6))
fig1.patch.set_facecolor(BG)
ax1.set_facecolor(BG)

methods = avg_aer.index.tolist()
values  = avg_aer.values.tolist()
max_val = max(values)

bars = ax1.bar(
    methods, values,
    color=[COLORS[m] for m in methods],
    hatch=[HATCH[m]  for m in methods],
    width=0.45,
    edgecolor="black",
    linewidth=0.6,
)

for bar, val in zip(bars, values):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + max_val * 0.015,
        f"{val:.4f}",
        ha="center", va="bottom",
        color="black", fontsize=7,
        fontfamily="serif",
    )

ax1.set_ylabel("AER  (Δ P / GPU-hours)", fontsize=7)
ax1.set_ylim(0, max_val * 1.22)
ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
ax1.tick_params(axis="x", length=0)
ax1.legend(
    handles=legend_elements, ncol=3,
    fontsize=6, frameon=True, edgecolor="#aaaaaa",
    loc="upper left", bbox_to_anchor=(0, 1.0),
)

fig1.suptitle(
    "Figure 1a. Average AER by alignment method",
    fontsize=8, fontweight="bold", y=1.01, fontfamily="serif",
)

fig1.tight_layout()
fig1.savefig("aer_plot_1a.png", dpi=DPI, bbox_inches="tight", facecolor=BG)
print("Saved to aer_plot_1a.png")

# ── Figure 1b: AER per run ───────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(SINGLE_COL_W, 2.8))
fig2.patch.set_facecolor(BG)
ax2.set_facecolor(BG)

x_positions, x_labels, bar_vals, bar_cols, bar_hatch = [], [], [], [], []
x = 0
group_centers = {}

for method in method_order:
    group_df = df[df["Method"] == method]
    if group_df.empty:
        continue
    start_x = x
    for _, row in group_df.iterrows():
        x_positions.append(x)
        x_labels.append(row["Run"])
        bar_vals.append(row["AER"])
        bar_cols.append(COLORS[method])
        bar_hatch.append(HATCH[method])
        x += 1
    group_centers[method] = (start_x + x - 1) / 2
    x += 0.5

for xp, val, color, hatch in zip(x_positions, bar_vals, bar_cols, bar_hatch):
    ax2.bar(xp, val, color=color, hatch=hatch, width=0.65,
            edgecolor="black", linewidth=0.6)

ax2.set_xticks(x_positions)
ax2.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=6.5)
ax2.set_ylabel("AER  (Δ win rate / GPU-hours)", fontsize=7)
ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
ax2.tick_params(axis="x", length=0)

# Method bracket labels above bars
y_top = ax2.get_ylim()[1]
for method, cx in group_centers.items():
    ax2.text(cx, y_top * 0.96, method, ha="center", va="top",
             fontsize=7, color=COLORS[method], fontweight="bold",
             fontfamily="serif")

fig2.suptitle(
    "Figure 1b. AER per run, grouped by alignment method",
    fontsize=8, fontweight="bold", y=1.01, fontfamily="serif",
)

fig2.tight_layout()
fig2.savefig("aer_plot_1b.png", dpi=DPI, bbox_inches="tight", facecolor=BG)
print("Saved to aer_plot_1b.png")

plt.show()