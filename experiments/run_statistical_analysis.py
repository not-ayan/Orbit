"""
Statistical Significance Analysis for ORBIT Multi-Seed Transfer Benchmarks.

Computes per-condition mean +/- std, 95% bootstrap confidence intervals,
and paired Wilcoxon signed-rank tests for:
- Hypothesis 1: Pretrained + Adapter vs. Scratch Transformer
- Hypothesis 2: Pretrained + Adapter vs. Pretrained + Full Fine-Tune
- Baseline Control: Pretrained + Adapter vs. LSTM Autoencoder
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.stats import wilcoxon


METRICS = [
    "timestamp_auroc",
    "timestamp_pr_auc",
    "timestamp_f1",
    "event_f1",
]


def bootstrap_ci(
    values: List[float],
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Computes deterministic percentile bootstrap confidence interval for the mean."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    if len(arr) == 1 or np.allclose(arr, arr[0]):
        return (float(arr[0]), float(arr[0]))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    low = float(np.quantile(boot_means, alpha))
    high = float(np.quantile(boot_means, 1.0 - alpha))
    return low, high


def paired_wilcoxon(
    vals_a: List[float],
    vals_b: List[float],
    alternative: str = "greater",
) -> Dict[str, Any]:
    """Runs paired Wilcoxon signed-rank test safely (handles identical/zero-diff vectors)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    mean_diff = float(np.mean(diff))
    ci_low, ci_high = bootstrap_ci(diff.tolist())

    if np.allclose(diff, 0.0):
        return {
            "n": len(diff),
            "mean_diff": 0.0,
            "diff_ci_95": [0.0, 0.0],
            "statistic": None,
            "p_value": 1.0,
            "note": "all paired differences are zero",
        }

    stat, p_val = wilcoxon(a, b, alternative=alternative, zero_method="wilcox")
    return {
        "n": len(diff),
        "mean_diff": round(mean_diff, 6),
        "diff_ci_95": [round(ci_low, 6), round(ci_high, 6)],
        "statistic": float(stat),
        "p_value": float(p_val),
        "significant_0_05": bool(p_val < 0.05),
    }


def analyze_summary(summary_path: Path, out_dir: Path) -> Dict[str, Any]:
    """Analyzes multi_seed_benchmark_summary.json and writes JSON + Markdown reports."""
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Index completed per-seed runs by (budget_percent, model_type) -> {seed: run_dict}
    by_budget_model: Dict[float, Dict[str, Dict[int, Dict[str, Any]]]] = {}
    summary_stats: List[Dict[str, Any]] = []

    for entry in data:
        budget = float(entry["budget_percent"])
        mtype = entry["type"]
        runs = [r for r in entry.get("per_seed_runs", []) if r.get("status") == "COMPLETED"]
        if not runs:
            summary_stats.append(
                {
                    "name": entry["name"],
                    "type": mtype,
                    "budget_percent": budget,
                    "status": entry.get("status", "UNAVAILABLE"),
                    "reason": entry.get("reason", ""),
                }
            )
            continue

        by_budget_model.setdefault(budget, {})[mtype] = {int(r["seed"]): r for r in runs}

        cond_stat: Dict[str, Any] = {
            "name": entry["name"],
            "type": mtype,
            "budget_percent": budget,
            "status": "COMPLETED",
            "num_seeds": len(runs),
            "metrics": {},
        }
        for metric in METRICS:
            vals = [float(r[metric]) for r in runs if r.get(metric) is not None]
            if vals:
                ci_low, ci_high = bootstrap_ci(vals)
                cond_stat["metrics"][metric] = {
                    "mean": round(float(np.mean(vals)), 6),
                    "std": round(float(np.std(vals)), 6),
                    "ci_95": [round(ci_low, 6), round(ci_high, 6)],
                    "values": vals,
                }
        summary_stats.append(cond_stat)

    comparisons = [
        ("H1_adapter_vs_scratch", "pretrained_adapter", "scratch_transformer"),
        ("H2_adapter_vs_finetune", "pretrained_adapter", "pretrained_finetune"),
        ("Ctrl_adapter_vs_lstm", "pretrained_adapter", "lstm_autoencoder"),
    ]

    hypothesis_tests: List[Dict[str, Any]] = []
    for budget in sorted(by_budget_model.keys()):
        models = by_budget_model[budget]
        for label, type_a, type_b in comparisons:
            if type_a not in models or type_b not in models:
                continue
            common_seeds = sorted(set(models[type_a].keys()) & set(models[type_b].keys()))
            if not common_seeds:
                continue
            test_entry: Dict[str, Any] = {
                "hypothesis": label,
                "budget_percent": budget,
                "model_a": type_a,
                "model_b": type_b,
                "seeds": common_seeds,
                "metrics": {},
            }
            for metric in METRICS:
                vals_a = [float(models[type_a][s][metric]) for s in common_seeds]
                vals_b = [float(models[type_b][s][metric]) for s in common_seeds]
                test_entry["metrics"][metric] = {
                    "one_sided_greater": paired_wilcoxon(vals_a, vals_b, alternative="greater"),
                    "two_sided": paired_wilcoxon(vals_a, vals_b, alternative="two-sided"),
                }
            hypothesis_tests.append(test_entry)

    report = {
        "source_summary": str(summary_path),
        "condition_statistics": summary_stats,
        "hypothesis_tests": hypothesis_tests,
    }
    (out_dir / "statistical_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Build Markdown report
    lines = [
        "# ORBIT Statistical Analysis Report",
        "",
        f"**Source Summary:** `{summary_path}`",
        "",
        "## 1. Per-Condition Summary (Mean ± Std, 95% Bootstrap CI)",
        "",
        "| Condition | Budget | Seeds | Timestamp AUROC | Timestamp PR-AUC | Timestamp F1 | Event F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in summary_stats:
        if c["status"] != "COMPLETED":
            lines.append(f"| {c['name']} | {c['budget_percent']}% | — | {c['status']} | — | — | — |")
            continue
        m = c["metrics"]
        def fmt(k: str) -> str:
            if k not in m:
                return "N/A"
            v = m[k]
            return f"{v['mean']:.4f} ± {v['std']:.4f} [{v['ci_95'][0]:.4f}, {v['ci_95'][1]:.4f}]"
        lines.append(
            f"| {c['name']} | {c['budget_percent']}% | {c['num_seeds']} | "
            f"{fmt('timestamp_auroc')} | {fmt('timestamp_pr_auc')} | {fmt('timestamp_f1')} | {fmt('event_f1')} |"
        )

    lines.extend([
        "",
        "## 2. Paired Wilcoxon Signed-Rank Tests",
        "",
        "| Hypothesis | Budget | Metric | Mean Δ (A - B) | 95% CI of Δ | One-Sided p (A > B) | Two-Sided p |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
    ])
    for h in hypothesis_tests:
        for metric, res in h["metrics"].items():
            g = res["one_sided_greater"]
            t = res["two_sided"]
            lines.append(
                f"| {h['hypothesis']} | {h['budget_percent']}% | `{metric}` | "
                f"{g['mean_diff']:+.4f} | [{g['diff_ci_95'][0]:+.4f}, {g['diff_ci_95'][1]:+.4f}] | "
                f"{g['p_value']:.4f} | {t['p_value']:.4f} |"
            )

    (out_dir / "statistical_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="ORBIT Statistical Significance Analysis")
    parser.add_argument(
        "--summary-path",
        type=str,
        default="results/transfer_experiments/wadi_to_swat_repaired/multi_seed_benchmark_summary.json",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results/transfer_experiments/wadi_to_swat_repaired",
    )
    args = parser.parse_args()
    report = analyze_summary(Path(args.summary_path), Path(args.out_dir))
    print(f"Statistical analysis written to {args.out_dir}/statistical_analysis.json and .md")
    print(f"Evaluated {len(report['condition_statistics'])} conditions and {len(report['hypothesis_tests'])} paired comparisons.")


if __name__ == "__main__":
    main()
