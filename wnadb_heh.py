"""
KTO Training Analysis Script
Fetches metrics from W&B, computes accuracy proxy, and plots graphs.

Usage:
    pip install wandb matplotlib pandas
    python kto_wandb_analysis.py --entity YOUR_ENTITY --project YOUR_PROJECT --run_id YOUR_RUN_ID
"""

import argparse
import wandb
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from matplotlib.ticker import MaxNLocator

# ── Color palette ──────────────────────────────────────────────────────────────
COLORS = {
    "chosen":   "#4CAF50",
    "rejected": "#F44336",
    "margin":   "#2196F3",
    "accuracy": "#FF9800",
    "loss":     "#9C27B0",
    "kl":       "#00BCD4",
    "bg":       "#0F1117",
    "grid":     "#1E2130",
    "text":     "#E0E0E0",
    "subtext":  "#888888",
}


def fetch_run_history(entity: str, project: str, run_id: str) -> pd.DataFrame:
    """Pull all logged metrics from a W&B run into a DataFrame."""
    api = wandb.Api()
    run = api.run(f"{entity}/{project}/{run_id}")

    print(f"Found run: '{run.name}'  |  state: {run.state}")

    # Pull full history (all steps)
    history = run.history(
        keys=[
            "eval/rewards/chosen",
            "eval/rewards/rejected",
            "eval/rewards/margins",
            "eval/loss",
            "eval/kl",
            "eval/logps/chosen",
            "eval/logps/rejected",
            "_step",
        ],
        pandas=True,
    )

    if history.empty:
        raise ValueError("No eval metrics found. Make sure eval is enabled and the run has finished at least one eval step.")

    history = history.sort_values("_step").reset_index(drop=True)
    print(f"Fetched {len(history)} eval steps.")
    return history


def compute_accuracy(df: pd.DataFrame) -> pd.DataFrame:
    """
    KTO accuracy proxy:
        accuracy = mean(rewards/chosen > rewards/rejected)

    Because KTO is unpaired, we compare the *mean* reward at each eval step.
    A value > 0.5 means chosen completions are rewarded more on average.
    """
    if "eval/rewards/chosen" not in df.columns or "eval/rewards/rejected" not in df.columns:
        print(" rewards/chosen or rewards/rejected not found – skipping accuracy.")
        df["accuracy"] = np.nan
        return df

    # Step-level proxy: chosen_reward > rejected_reward at that eval checkpoint
    df["accuracy"] = (df["eval/rewards/chosen"] > df["eval/rewards/rejected"]).astype(float)

    # Also compute a rolling accuracy to smooth noise
    df["accuracy_rolling"] = df["accuracy"].rolling(window=3, min_periods=1).mean()

    final_acc = df["accuracy_rolling"].iloc[-1]
    print(f"Final accuracy proxy (rolling mean): {final_acc:.2%}")
    return df


def style_ax(ax, title, xlabel="Step", ylabel=""):
    """Apply dark theme styling to an axis."""
    ax.set_facecolor(COLORS["bg"])
    ax.set_title(title, color=COLORS["text"], fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, color=COLORS["subtext"], fontsize=9)
    ax.set_ylabel(ylabel, color=COLORS["subtext"], fontsize=9)
    ax.tick_params(colors=COLORS["subtext"], labelsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for spine in ax.spines.values():
        spine.set_edgecolor(COLORS["grid"])
    ax.grid(color=COLORS["grid"], linestyle="--", linewidth=0.5, alpha=0.7)


def plot_metrics(df: pd.DataFrame, run_name: str, save_path: str = "kto_analysis.png"):
    steps = df["_step"]

    fig = plt.figure(figsize=(18, 12), facecolor=COLORS["bg"])
    fig.suptitle(
        f"KTO Training Analysis  ·  {run_name}",
        color=COLORS["text"], fontsize=15, fontweight="bold", y=0.98
    )

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── 1. Accuracy ─────────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(steps, df["accuracy"], color=COLORS["accuracy"], alpha=0.3, linewidth=1, label="Per-step")
    ax1.plot(steps, df["accuracy_rolling"], color=COLORS["accuracy"], linewidth=2.5, label="Rolling mean (3)")
    ax1.axhline(0.5, color="white", linestyle=":", linewidth=1, alpha=0.5, label="Chance (0.5)")
    ax1.fill_between(steps, 0.5, df["accuracy_rolling"], where=(df["accuracy_rolling"] >= 0.5),
                     alpha=0.15, color=COLORS["chosen"])
    ax1.fill_between(steps, 0.5, df["accuracy_rolling"], where=(df["accuracy_rolling"] < 0.5),
                     alpha=0.15, color=COLORS["rejected"])
    ax1.legend(fontsize=8, facecolor=COLORS["grid"], labelcolor=COLORS["text"])
    ax1.set_ylim(-0.05, 1.05)
    style_ax(ax1, "Accuracy Proxy  (chosen reward > rejected reward)", ylabel="Accuracy")

    # ── 2. Loss ──────────────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    if "eval/loss" in df.columns:
        ax2.plot(steps, df["eval/loss"], color=COLORS["loss"], linewidth=2)
        ax2.fill_between(steps, df["eval/loss"], alpha=0.15, color=COLORS["loss"])
    style_ax(ax2, "Eval Loss", ylabel="Loss")

    # ── 3. Rewards: chosen vs rejected ───────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, :2])
    if "eval/rewards/chosen" in df.columns:
        ax3.plot(steps, df["eval/rewards/chosen"], color=COLORS["chosen"], linewidth=2, label="Chosen")
    if "eval/rewards/rejected" in df.columns:
        ax3.plot(steps, df["eval/rewards/rejected"], color=COLORS["rejected"], linewidth=2, label="Rejected")
    ax3.legend(fontsize=8, facecolor=COLORS["grid"], labelcolor=COLORS["text"])
    style_ax(ax3, "Rewards: Chosen vs Rejected", ylabel="Reward")

    # ── 4. Reward Margin ─────────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    if "eval/rewards/margins" in df.columns:
        ax4.plot(steps, df["eval/rewards/margins"], color=COLORS["margin"], linewidth=2)
        ax4.fill_between(steps, df["eval/rewards/margins"], alpha=0.15, color=COLORS["margin"])
        ax4.axhline(0, color="white", linestyle=":", linewidth=1, alpha=0.4)
    style_ax(ax4, "Reward Margin\n(chosen − rejected)", ylabel="Margin")

    # ── 5. Log Probs ─────────────────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, :2])
    if "eval/logps/chosen" in df.columns:
        ax5.plot(steps, df["eval/logps/chosen"], color=COLORS["chosen"], linewidth=2, label="log p(chosen)")
    if "eval/logps/rejected" in df.columns:
        ax5.plot(steps, df["eval/logps/rejected"], color=COLORS["rejected"], linewidth=2, label="log p(rejected)")
    ax5.legend(fontsize=8, facecolor=COLORS["grid"], labelcolor=COLORS["text"])
    style_ax(ax5, "Log Probabilities", ylabel="log p")

    # ── 6. KL Divergence ─────────────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 2])
    if "eval/kl" in df.columns:
        ax6.plot(steps, df["eval/kl"], color=COLORS["kl"], linewidth=2)
        ax6.fill_between(steps, df["eval/kl"], alpha=0.15, color=COLORS["kl"])
    style_ax(ax6, "KL Divergence", ylabel="KL")

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    print(f"Plot saved to: {save_path}")
    plt.show()


def print_summary(df: pd.DataFrame):
    print("\n" + "═" * 50)
    print("  KTO TRAINING SUMMARY")
    print("═" * 50)

    metrics = {
        "Final Loss":            ("eval/loss",             "↓ lower is better"),
        "Final Reward Margin":   ("eval/rewards/margins",  "↑ higher is better"),
        "Final Chosen Reward":   ("eval/rewards/chosen",   "↑ higher is better"),
        "Final Rejected Reward": ("eval/rewards/rejected", "↓ lower is better"),
        "Final KL":              ("eval/kl",               "monitor for drift"),
    }

    for label, (col, hint) in metrics.items():
        if col in df.columns:
            val = df[col].dropna().iloc[-1]
            print(f"  {label:<26} {val:>10.4f}   ({hint})")

    if "accuracy_rolling" in df.columns:
        acc = df["accuracy_rolling"].iloc[-1]
        trend = "Learning!" if acc > 0.5 else " Not yet distinguishing chosen from rejected"
        print(f"  {'Accuracy Proxy':<26} {acc:>10.2%}   {trend}")

    print("═" * 50 + "\n")


def main():
    parser = argparse.ArgumentParser(description="KTO W&B Analysis")
    parser.add_argument("--entity",  required=True, help="W&B entity (username or team)")
    parser.add_argument("--project", required=True, help="W&B project name")
    parser.add_argument("--run_id",  required=True, help="W&B run ID (e.g. abc123xy)")
    parser.add_argument("--save",    default="kto_analysis.png", help="Output plot path")
    args = parser.parse_args()

    df = fetch_run_history(args.entity, args.project, args.run_id)
    df = compute_accuracy(df)
    print_summary(df)
    plot_metrics(df, run_name=args.run_id, save_path=args.save)

    # Optionally save CSV
    csv_path = args.save.replace(".png", "_metrics.csv")
    df.to_csv(csv_path, index=False)
    print(f"Metrics CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()