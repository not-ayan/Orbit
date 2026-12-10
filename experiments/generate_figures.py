"""
Publication-Ready Figure Generation for ORBIT (Matplotlib + Okabe-Ito Palette).

Generates multi-panel figures with redundant color/marker/linestyle encodings,
explicit sample sizes (n=5 seeds), and uncertainty intervals (mean +/- std).
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Colorblind-safe Okabe-Ito palette
MODEL_STYLES = {
    "pretrained_adapter": {
        "label": "ORBIT Pretrained + Adapter (8.3% params)",
        "color": "#0072B2",  # Blue
        "marker": "o",
        "linestyle": "-",
    },
    "scratch_transformer": {
        "label": "Scratch Transformer",
        "color": "#D55E00",  # Vermilion
        "marker": "s",
        "linestyle": "--",
    },
    "pretrained_finetune": {
        "label": "Pretrained + Full Fine-Tune",
        "color": "#009E73",  # Bluish green
        "marker": "^",
        "linestyle": "-.",
    },
    "lstm_autoencoder": {
        "label": "LSTM Autoencoder",
        "color": "#CC79A7",  # Reddish purple
        "marker": "D",
        "linestyle": ":",
    },
}

BUDGETS = [1.0, 5.0, 10.0, 100.0]
X_POS = np.arange(len(BUDGETS))
X_LABELS = ["1%", "5%", "10%", "100%"]


def _load_grouped(summary_path: Path) -> Dict[str, Dict[float, Dict[str, Any]]]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    grouped: Dict[str, Dict[float, Dict[str, Any]]] = {}
    for entry in data:
        if entry.get("status") != "COMPLETED":
            continue
        mtype = entry["type"]
        budget = float(entry["budget_percent"])
        grouped.setdefault(mtype, {})[budget] = entry
    return grouped


def plot_budget_scaling(grouped: Dict[str, Dict[float, Dict[str, Any]]], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    panels = [
        ("timestamp_auroc", "Timestamp AUROC", (0.35, 0.92)),
        ("timestamp_pr_auc", "Timestamp PR-AUC", (0.0, 0.38)),
    ]

    for ax, (metric, ylabel, ylim) in zip(axes, panels):
        for mtype, style in MODEL_STYLES.items():
            if mtype not in grouped:
                continue
            means, stds = [], []
            for idx, b in enumerate(BUDGETS):
                entry = grouped[mtype].get(b)
                if entry is None:
                    means.append(np.nan)
                    stds.append(0.0)
                    continue
                vals = [float(r[metric]) for r in entry["per_seed_runs"] if r.get("status") == "COMPLETED"]
                means.append(float(np.mean(vals)))
                stds.append(float(np.std(vals)))
                # Plot individual seed points with slight deterministic x-offset
                offsets = np.linspace(-0.08, 0.08, len(vals))
                ax.scatter(
                    np.full(len(vals), idx) + offsets,
                    vals,
                    color=style["color"],
                    alpha=0.35,
                    s=18,
                    zorder=2,
                )

            ax.errorbar(
                X_POS,
                means,
                yerr=stds,
                label=style["label"],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=2.0,
                markersize=6,
                capsize=4,
                zorder=3,
            )

        ax.set_xticks(X_POS, X_LABELS)
        ax.set_xlabel("Target-Domain Normal Data Budget (% of SWaT Pool)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_title("A. Discrimination (Timestamp AUROC)")
    axes[1].set_title("B. Precision-Recall AUC (Timestamp PR-AUC)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("WADI → SWaT Few-Shot Transfer (Mean ± SD, n = 5 seeds)", fontsize=12, fontweight="bold")
    fig.savefig(out_dir / "fig1_budget_scaling_auroc_prauc.png", dpi=300)
    plt.close(fig)


def plot_pretraining_curve(pretrain_history_path: Path, out_dir: Path) -> None:
    if not pretrain_history_path.exists():
        return
    hist = json.loads(pretrain_history_path.read_text(encoding="utf-8"))
    epochs = np.arange(1, len(hist["masked_train_loss"]) + 1)

    fig, ax = plt.subplots(figsize=(6.5, 4.0), layout="constrained")
    ax.plot(epochs, hist["masked_train_loss"], color="#0072B2", marker="o", linewidth=2.0, label="Masked Train MSE")
    ax.plot(epochs, hist["masked_val_loss"], color="#D55E00", marker="s", linestyle="--", linewidth=2.0, label="Masked Validation MSE")
    ax.set_xticks(epochs)
    ax.set_xlabel("Pretraining Epoch")
    ax.set_ylabel("Masked Reconstruction MSE")
    ax.set_title("WADI Source Self-Supervised Masked Pretraining (20% Hybrid Mask)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(out_dir / "fig2_pretraining_loss.png", dpi=300)
    plt.close(fig)


def plot_event_vs_timestamp_f1(grouped: Dict[str, Dict[float, Dict[str, Any]]], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    panels = [
        ("timestamp_f1", "Unadjusted Timestamp F1", (0.0, 0.12)),
        ("event_f1", "Optimal Bipartite Event F1", (0.0, 0.25)),
    ]

    for ax, (metric, ylabel, ylim) in zip(axes, panels):
        for mtype, style in MODEL_STYLES.items():
            if mtype not in grouped:
                continue
            means, stds = [], []
            for b in BUDGETS:
                entry = grouped[mtype].get(b)
                if entry is None:
                    means.append(np.nan)
                    stds.append(0.0)
                    continue
                vals = [float(r[metric]) for r in entry["per_seed_runs"] if r.get("status") == "COMPLETED"]
                means.append(float(np.mean(vals)))
                stds.append(float(np.std(vals)))

            ax.errorbar(
                X_POS,
                means,
                yerr=stds,
                label=style["label"],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=2.0,
                markersize=6,
                capsize=4,
            )

        ax.set_xticks(X_POS, X_LABELS)
        ax.set_xlabel("Target-Domain Normal Data Budget (% of SWaT Pool)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_title("A. Unadjusted Timestamp F1 (99th Pct Threshold)")
    axes[1].set_title("B. Optimal Kuhn-Munkres Event F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("Thresholded Detection Performance Across Target Budgets (n = 5 seeds)", fontsize=12, fontweight="bold")
    fig.savefig(out_dir / "fig3_event_vs_timestamp_f1.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ORBIT publication figures")
    parser.add_argument(
        "--summary-path",
        type=str,
        default="results/transfer_experiments/wadi_to_swat_repaired/multi_seed_benchmark_summary.json",
    )
    parser.add_argument(
        "--pretrain-history",
        type=str,
        default="results/pretraining/wadi/pretrain_history.json",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="ORBIT_RESEARCH_PROGRESS_REPORT/figures",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grouped = _load_grouped(Path(args.summary_path))
    plot_budget_scaling(grouped, out_dir)
    plot_pretraining_curve(Path(args.pretrain_history), out_dir)
    plot_event_vs_timestamp_f1(grouped, out_dir)
    print(f"Generated figures in {out_dir}")


if __name__ == "__main__":
    main()
