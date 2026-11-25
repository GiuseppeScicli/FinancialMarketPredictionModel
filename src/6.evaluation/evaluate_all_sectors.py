from __future__ import annotations

"""
Unified cross-sector evaluation, selection-bias audit, and figure generation.

Reads the saved modeling outputs (`model_comparison.json` across all 11 GICS
sectors and out-of-sample company-week predictions) without retraining any model.

Produces:
- `src/6.evaluation/best_models_summary_validation.csv`  (strictly validation-selected)
- `src/6.evaluation/model_sector_matrix.csv`             (all models x 11 sectors)
- `src/6.evaluation/out_of_sample_diagnostics.csv`       (AUC, F1, Balanced Acc, Brier)
- `reports/figures/01_sector_performance_benchmark.png`
- `reports/figures/02_model_sector_heatmap.png`
- `reports/figures/03_selection_bias_and_confidence.png`
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

EVALUATION_DIR = Path(__file__).resolve().parent
SRC_DIR = EVALUATION_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
MODELING_DIR = SRC_DIR / "4.modeling" / "classic_ML_model"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

EXCLUDED_MODELS = {"null_model", "always_zero", "always_one"}
BENCHMARK_MODELS = ("null_model", "always_one", "always_zero")
CONFIDENCE_Z_95 = 1.96

PALETTE = {
    "primary": "#1f4e79",
    "accent": "#2a9d8f",
    "warn": "#e07a5f",
    "gold": "#e9c46a",
    "muted": "#6c757d",
    "dark": "#264653",
}


def sector_sort_key(path: Path) -> tuple[int, str]:
    prefix, _, name = path.name.partition(".")
    if prefix.isdigit():
        return int(prefix), name
    return 999, path.name


def iter_sector_modeling_dirs(modeling_dir: Path = MODELING_DIR) -> list[Path]:
    return sorted(
        [
            p
            for p in modeling_dir.iterdir()
            if p.is_dir() and (p / "orchestrator_results" / "model_comparison.json").exists()
        ],
        key=sector_sort_key,
    )


def wilson_or_normal_ci_95(accuracy: float, n: int) -> tuple[float, float]:
    """Return 95% confidence interval bounds for a binomial proportion."""
    if n <= 0:
        raise ValueError(f"Sample size n must be positive, got {n}.")
    margin = CONFIDENCE_Z_95 * math.sqrt(max(0.0, accuracy * (1.0 - accuracy)) / n)
    return max(0.0, accuracy - margin), min(1.0, accuracy + margin)


def select_best_model_entry(
    ranking: list[dict],
    *,
    selection_metric: str = "validation_accuracy",
) -> dict:
    """Select the best non-benchmark model strictly by `selection_metric`."""
    eligible = [
        item
        for item in ranking
        if item["model"] not in EXCLUDED_MODELS and item.get(selection_metric) is not None
    ]
    if not eligible:
        raise ValueError(f"No eligible models contain `{selection_metric}`.")
    return max(eligible, key=lambda item: float(item[selection_metric]))


def load_all_model_comparisons(modeling_dir: Path = MODELING_DIR) -> pd.DataFrame:
    """Load all 11 sectors x 8 models comparison entries into a single DataFrame."""
    rows: list[dict] = []
    for sector_dir in iter_sector_modeling_dirs(modeling_dir):
        sector_code_str, _, sector_name = sector_dir.name.partition(".")
        mc_path = sector_dir / "orchestrator_results" / "model_comparison.json"
        data = json.loads(mc_path.read_text(encoding="utf-8"))
        sizes = data["dataset_sizes"]
        for entry in data["ranking"]:
            rows.append(
                {
                    "sector_code": int(sector_code_str) if sector_code_str.isdigit() else 999,
                    "sector_folder": sector_dir.name,
                    "sector": sector_name or sector_dir.name,
                    "model": entry["model"],
                    "is_benchmark": entry["model"] in EXCLUDED_MODELS,
                    "validation_accuracy": entry.get("validation_accuracy"),
                    "test_accuracy": float(entry["test_accuracy"]),
                    "n_train": int(sizes["training"]),
                    "n_validation": int(sizes["validation"]),
                    "n_test": int(sizes["test"]),
                    "selected_variables": entry.get("selected_variables"),
                }
            )
    if not rows:
        raise FileNotFoundError(f"No model_comparison.json files found in {modeling_dir}")
    return pd.DataFrame(rows).sort_values(["sector_code", "model"]).reset_index(drop=True)


def build_validation_selected_summary(matrix_df: pd.DataFrame) -> pd.DataFrame:
    """Build per-sector summary choosing each sector's winner strictly on validation."""
    summary_rows: list[dict] = []

    for sector_code, group in matrix_df.groupby("sector_code", sort=True):
        sector_name = str(group["sector"].iloc[0])
        n_train = int(group["n_train"].iloc[0])
        n_val = int(group["n_validation"].iloc[0])
        n_test = int(group["n_test"].iloc[0])

        ranking = group.to_dict(orient="records")
        val_best = select_best_model_entry(ranking, selection_metric="validation_accuracy")
        oracle_best = select_best_model_entry(ranking, selection_metric="test_accuracy")

        benchmarks = {
            row["model"]: float(row["test_accuracy"])
            for row in ranking
            if row["model"] in BENCHMARK_MODELS
        }

        test_acc = float(val_best["test_accuracy"])
        ci_low, ci_high = wilson_or_normal_ci_95(test_acc, n_test)

        summary_rows.append(
            {
                "sector_code": int(sector_code),
                "sector": sector_name,
                "selected_model": val_best["model"],
                "validation_accuracy": float(val_best["validation_accuracy"]),
                "test_accuracy": test_acc,
                "test_ci_low": ci_low,
                "test_ci_high": ci_high,
                "test_accuracy_ci_95": f"[{ci_low:.4f}, {ci_high:.4f}]",
                "null_model_test_accuracy": benchmarks.get("null_model", np.nan),
                "always_one_test_accuracy": benchmarks.get("always_one", np.nan),
                "always_zero_test_accuracy": benchmarks.get("always_zero", np.nan),
                "delta_null_model": test_acc - benchmarks.get("null_model", np.nan),
                "delta_always_one": test_acc - benchmarks.get("always_one", np.nan),
                "oracle_test_model": oracle_best["model"],
                "oracle_test_accuracy": float(oracle_best["test_accuracy"]),
                "selection_bias_gap": float(oracle_best["test_accuracy"]) - test_acc,
                "n_train": n_train,
                "n_validation": n_val,
                "n_test": n_test,
            }
        )

    return pd.DataFrame(summary_rows).sort_values("sector_code").reset_index(drop=True)


def evaluate_saved_predictions(evaluation_dir: Path = EVALUATION_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute richer classification diagnostics on saved 2026 company-week predictions."""
    frames: list[pd.DataFrame] = []
    for sector_dir in sorted(
        [p for p in evaluation_dir.iterdir() if p.is_dir() and not p.name.startswith("__")],
        key=sector_sort_key,
    ):
        pred_path = sector_dir / "best_model_predictions_per_company.csv"
        if not pred_path.exists():
            continue
        df = pd.read_csv(pred_path)
        sector_code_str, _, sector_name = sector_dir.name.partition(".")
        df["sector_code"] = int(sector_code_str) if sector_code_str.isdigit() else 999
        df["sector"] = sector_name or sector_dir.name
        frames.append(df)

    if not frames:
        return pd.DataFrame(), pd.DataFrame()

    all_preds = pd.concat(frames, ignore_index=True)
    y_true = all_preds["AdjClosePrice_t+1_Up"].astype(int).to_numpy()
    y_pred = all_preds["predicted_AdjClosePrice_t+1_Up"].astype(int).to_numpy()
    conf = all_preds["predicted_probability"].astype(float).to_numpy()
    p_up = np.where(y_pred == 1, conf, 1.0 - conf)
    all_preds["prob_up"] = p_up

    diag_rows: list[dict] = []
    for sector_code, grp in all_preds.groupby("sector_code", sort=True):
        yt = grp["AdjClosePrice_t+1_Up"].astype(int).to_numpy()
        yp = grp["predicted_AdjClosePrice_t+1_Up"].astype(int).to_numpy()
        pu = grp["prob_up"].to_numpy()
        has_both = len(np.unique(yt)) >= 2
        diag_rows.append(
            {
                "sector_code": int(sector_code),
                "sector": str(grp["sector"].iloc[0]),
                "n_test": len(grp),
                "positive_rate": float(yt.mean()),
                "accuracy": float((yt == yp).mean()),
                "balanced_accuracy": float(balanced_accuracy_score(yt, yp)) if has_both else np.nan,
                "f1_score": float(f1_score(yt, yp, zero_division=0)),
                "roc_auc": float(roc_auc_score(yt, pu)) if has_both else np.nan,
                "brier_score": float(brier_score_loss(yt, pu)),
            }
        )

    # Pooled overall row
    diag_rows.append(
        {
            "sector_code": 0,
            "sector": "ALL SECTORS (POOLED)",
            "n_test": len(all_preds),
            "positive_rate": float(y_true.mean()),
            "accuracy": float((y_true == y_pred).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, p_up)),
            "brier_score": float(brier_score_loss(y_true, p_up)),
        }
    )

    return pd.DataFrame(diag_rows), all_preds


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#d0d7de",
            "grid.color": "#e9ecef",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
        }
    )


def plot_sector_performance(val_summary: pd.DataFrame, out_path: Path) -> Path:
    """Plot validation-selected 2026 test accuracy vs null_model baseline per sector."""
    df = val_summary.sort_values("delta_null_model", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left: Validation-selected test accuracy +/- 95% CI vs Null model
    ax = axes[0]
    err_low = df["test_accuracy"] - df["test_ci_low"]
    err_high = df["test_ci_high"] - df["test_accuracy"]
    colors = [PALETTE["accent"] if d >= 0 else PALETTE["warn"] for d in df["delta_null_model"]]

    ax.barh(y_pos, df["test_accuracy"], color=colors, alpha=0.85, height=0.62, label="Val-Selected Model (2026 Test)")
    ax.errorbar(
        df["test_accuracy"],
        y_pos,
        xerr=[err_low, err_high],
        fmt="none",
        ecolor="#2b2d42",
        elinewidth=1.2,
        capsize=3,
    )
    ax.scatter(
        df["null_model_test_accuracy"],
        y_pos,
        color=PALETTE["dark"],
        marker="D",
        s=48,
        zorder=5,
        label="Null Baseline (2026 Test)",
    )
    ax.axvline(0.50, color=PALETTE["muted"], linestyle="--", linewidth=1.1, label="50% Chance")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{row.sector} (n={row.n_test})" for row in df.itertuples()])
    ax.set_xlim(0.10, 0.90)
    ax.set_xlabel("Out-of-Sample Test Accuracy (2026)")
    ax.set_title("Validation-Selected Models vs. Null Baseline (with 95% CI)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True, fontsize=8.5)

    # Right: Accuracy Delta vs Null Model + 2026 Up-Week Market Drift annotation
    ax2 = axes[1]
    ax2.barh(y_pos, df["delta_null_model"] * 100, color=colors, alpha=0.88, height=0.62)
    ax2.axvline(0.0, color="#343a40", linewidth=1.0)
    for idx, row in df.iterrows():
        val = row["delta_null_model"] * 100
        offset = 1.2 if val >= 0 else -1.2
        ha = "left" if val >= 0 else "right"
        ax2.text(
            val + offset,
            idx,
            f"{val:+.1f} pp (up={row['always_one_test_accuracy']*100:.0f}%)",
            va="center",
            ha=ha,
            fontsize=8.2,
            color="#2b2d42",
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.set_xlim(-78, 36)
    ax2.set_xlabel("Accuracy Gain vs. Null Model (percentage points)")
    ax2.set_title("Out-of-Sample Alpha vs. 2026 Sector Up-Week Drift")

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_sector_heatmap(matrix_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot Validation (2025) and Test (2026) accuracy heatmaps across models and sectors."""
    sector_order = (
        matrix_df[["sector_code", "sector"]].drop_duplicates().sort_values("sector_code")["sector"].tolist()
    )
    val_models = ["neural_network", "xgboost", "random_forest", "lasso_logistic"]
    test_models = [
        "neural_network",
        "xgboost",
        "random_forest",
        "lasso_logistic",
        "logistic_regression",
        "null_model",
        "always_one",
    ]

    val_piv = (
        matrix_df.pivot(index="sector", columns="model", values="validation_accuracy")
        .reindex(index=sector_order, columns=val_models)
    )
    test_piv = (
        matrix_df.pivot(index="sector", columns="model", values="test_accuracy")
        .reindex(index=sector_order, columns=test_models)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.0, 1.55]})

    sns.heatmap(
        val_piv,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=0.40,
        vmax=0.70,
        linewidths=0.5,
        cbar_kws={"label": "Accuracy"},
        ax=axes[0],
    )
    axes[0].set_title("Validation Accuracy (2025)")
    axes[0].set_xlabel("Tuned Models")
    axes[0].set_ylabel("GICS Sector")
    axes[0].tick_params(axis="x", rotation=28)

    sns.heatmap(
        test_piv,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0.50,
        vmin=0.25,
        vmax=0.75,
        linewidths=0.5,
        cbar_kws={"label": "Accuracy"},
        ax=axes[1],
    )
    axes[1].set_title("Out-of-Sample Test Accuracy (2026)")
    axes[1].set_xlabel("Models & Baselines")
    axes[1].set_ylabel("")
    axes[1].set_yticklabels([])
    axes[1].tick_params(axis="x", rotation=28)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_selection_bias_and_confidence(
    matrix_df: pd.DataFrame,
    val_summary: pd.DataFrame,
    all_preds: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot cross-sector weighted accuracy (exposing selection bias) and confidence calibration."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Weighted cross-sector accuracy across strategies & models (n=870 test rows)
    total_test = val_summary["n_test"].sum()
    val_sel_w = float((val_summary["test_accuracy"] * val_summary["n_test"]).sum() / total_test)
    oracle_w = float((val_summary["oracle_test_accuracy"] * val_summary["n_test"]).sum() / total_test)

    model_w = {}
    for m, g in matrix_df.groupby("model"):
        model_w[m] = float((g["test_accuracy"] * g["n_test"]).sum() / g["n_test"].sum())

    bars = sorted(
        [
            ("Always One (2026 Bull Drift)", model_w["always_one"], PALETTE["muted"]),
            ("Null Model Baseline", model_w["null_model"], PALETTE["muted"]),
            ("Oracle Selection (Test Snooping)", oracle_w, PALETTE["warn"]),
            ("XGBoost (All Sectors)", model_w["xgboost"], PALETTE["primary"]),
            ("Random Forest (All Sectors)", model_w["random_forest"], PALETTE["primary"]),
            ("Neural Network (All Sectors)", model_w["neural_network"], PALETTE["primary"]),
            ("Val-Selected Winner (Leak-Free)", val_sel_w, PALETTE["accent"]),
            ("Lasso Logistic (All Sectors)", model_w["lasso_logistic"], PALETTE["primary"]),
        ],
        key=lambda item: item[1],
        reverse=True,
    )
    labels, vals, cols = zip(*bars)
    y_pos = np.arange(len(bars))

    ax = axes[0]
    ax.barh(y_pos, vals, color=cols, alpha=0.88, height=0.62)
    ax.axvline(0.50, color="#343a40", linestyle="--", linewidth=1.0)
    for idx, v in enumerate(vals):
        ax.text(v + 0.004, idx, f"{v*100:.2f}%", va="center", fontsize=8.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0.42, 0.59)
    ax.set_xlabel("Pooled Weighted 2026 Test Accuracy (n = 870)")
    ax.set_title(f"Selection Bias Audit: Oracle vs. Leak-Free (+{(oracle_w - val_sel_w)*100:.2f} pp gap)")

    # Right: Predicted Confidence Threshold vs Realized Out-of-Sample Accuracy
    ax2 = axes[1]
    if not all_preds.empty:
        y_true = all_preds["AdjClosePrice_t+1_Up"].astype(int).to_numpy()
        y_pred = all_preds["predicted_AdjClosePrice_t+1_Up"].astype(int).to_numpy()
        conf = all_preds["predicted_probability"].astype(float).to_numpy()

        thresholds = [0.50, 0.52, 0.54, 0.56, 0.58, 0.60]
        accs, covs, ns = [], [], []
        for thr in thresholds:
            mask = conf >= thr
            ns.append(int(mask.sum()))
            covs.append(float(mask.mean()) * 100)
            accs.append(float((y_true[mask] == y_pred[mask]).mean()) * 100 if mask.sum() > 0 else np.nan)

        ax2.plot(thresholds, accs, marker="o", color=PALETTE["warn"], linewidth=2.2, label="Realized Accuracy (%)")
        ax2.axhline(50.0, color=PALETTE["muted"], linestyle="--", linewidth=1.1, label="50% Chance")
        for thr, acc, n_cnt in zip(thresholds, accs, ns):
            ax2.annotate(f"n={n_cnt}", (thr, acc), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.3)

        ax2_twin = ax2.twinx()
        ax2_twin.bar(thresholds, covs, width=0.011, color=PALETTE["primary"], alpha=0.18, label="Sample Coverage (%)")
        ax2_twin.set_ylabel("Test Coverage (%)", color=PALETTE["primary"])
        ax2_twin.set_ylim(0, 115)

        ax2.set_ylim(30, 62)
        ax2.set_xlabel("Minimum Predicted Confidence Threshold")
        ax2.set_ylabel("Realized Out-of-Sample Accuracy (%)")
        ax2.set_title("Confidence Calibration Check (Overconfidence Under Shift)")
        ax2.legend(loc="lower left", frameon=True, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_evaluation(generate_figures: bool = True) -> dict[str, Path]:
    """Run full leak-free cross-sector evaluation and save CSVs and figures."""
    matrix_df = load_all_model_comparisons()
    val_summary = build_validation_selected_summary(matrix_df)
    diag_df, all_preds = evaluate_saved_predictions()

    outputs: dict[str, Path] = {}
    matrix_path = EVALUATION_DIR / "model_sector_matrix.csv"
    val_summary_path = EVALUATION_DIR / "best_models_summary_validation.csv"
    diag_path = EVALUATION_DIR / "out_of_sample_diagnostics.csv"

    matrix_df.to_csv(matrix_path, index=False)
    val_summary.to_csv(val_summary_path, index=False)
    outputs["model_sector_matrix"] = matrix_path
    outputs["best_models_summary_validation"] = val_summary_path

    if not diag_df.empty:
        diag_df.to_csv(diag_path, index=False)
        outputs["out_of_sample_diagnostics"] = diag_path

    if generate_figures:
        _apply_style()
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        outputs["fig_sector_benchmark"] = plot_sector_performance(
            val_summary, FIGURES_DIR / "01_sector_performance_benchmark.png"
        )
        outputs["fig_model_heatmap"] = plot_model_sector_heatmap(
            matrix_df, FIGURES_DIR / "02_model_sector_heatmap.png"
        )
        outputs["fig_selection_confidence"] = plot_selection_bias_and_confidence(
            matrix_df, val_summary, all_preds, FIGURES_DIR / "03_selection_bias_and_confidence.png"
        )

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run unified validation-based evaluation and generate summary figures."
    )
    parser.add_argument("--no-figures", action="store_true", help="Skip PNG figure generation.")
    args = parser.parse_args()

    outputs = run_evaluation(generate_figures=not args.no_figures)
    for label, path in outputs.items():
        print(f"Saved {label}: {path}")


if __name__ == "__main__":
    main()
