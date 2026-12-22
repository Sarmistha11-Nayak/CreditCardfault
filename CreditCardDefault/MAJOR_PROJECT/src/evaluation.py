# -*- coding: utf-8 -*-
"""
evaluation.py
=============
7-metric evaluation + all visualisations matching SABYASACHI-062-PAPER.

Metrics (Table IV of paper):
  accuracy, precision, recall, f1, roc_auc, pr_auc, balanced_accuracy

Plots generated:
  - class_distribution.png
  - eda_default_rate_by_pay0.png
  - eda_avg_bill_vs_payment.png
  - eda_age_distribution.png
  - eda_credit_limit_distribution.png
  - eda_correlation_heatmap.png
  - eda_smote_effect.png
  - confusion_matrix_<model>.png
  - roc_curves.png
  - pr_curves.png
  - model_comparison.png
  - baseline_vs_advanced.png
  - feature_importance_<model>.png   (for tree models)
  - shap_summary_<model>.png         (for tree models, if shap installed)
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve,
    average_precision_score, precision_recall_curve,
    balanced_accuracy_score,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.utils import save_figure, FIGURES_DIR


# ── 7-metric computation ──────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, y_prob=None, model_name: str = "") -> dict:
    """
    Compute all 7 metrics from Table IV of the paper.
    Returns a dict with keys matching the paper exactly.
    """
    metrics = {
        "model":             model_name,
        "accuracy":          round(float(accuracy_score(y_true, y_pred)), 4),
        "precision":         round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":            round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1":                round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
    }
    if y_prob is not None:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 4)
        metrics["pr_auc"]  = round(float(average_precision_score(y_true, y_prob)), 4)

    print(
        f"  [{model_name:22s}]  "
        f"acc={metrics['accuracy']:.4f}  "
        f"prec={metrics['precision']:.4f}  "
        f"rec={metrics['recall']:.4f}  "
        f"f1={metrics['f1']:.4f}"
        + (f"  roc={metrics['roc_auc']:.4f}  pr={metrics['pr_auc']:.4f}  "
           f"bal={metrics['balanced_accuracy']:.4f}" if y_prob is not None else "")
    )
    return metrics


# ── EDA plots ─────────────────────────────────────────────────────────────────

def plot_class_distribution(y, title="Class Distribution: Default vs No Default"):
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = y.value_counts().sort_index()
    colors = ["#4C72B0", "#DD8452"]
    bars = ax.bar(["No Default (0)", "Default (1)"], counts.values,
                  color=colors, edgecolor="white", linewidth=0.8)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 150,
                f"{val:,}\n({val/len(y)*100:.1f}%)",
                ha="center", va="bottom", fontsize=11)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_ylim(0, counts.max() * 1.22)
    sns.despine(ax=ax)
    save_figure(fig, "class_distribution.png")
    plt.close(fig)


def plot_smote_effect(y_train_pre, y_train_post):
    """Bar chart showing class counts before and after SMOTE (Fig. 5 of paper)."""
    pre  = pd.Series(y_train_pre).value_counts().sort_index()
    post = pd.Series(y_train_post).value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    colors = ["#4C72B0", "#DD8452"]
    for ax, counts, title in zip(
        axes,
        [pre, post],
        ["Before SMOTE", "After SMOTE"]
    ):
        bars = ax.bar(["No Default", "Default"], counts.values, color=colors, edgecolor="white")
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                    f"{val:,}", ha="center", va="bottom", fontsize=12, fontweight="bold")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylabel("Count (training partition)")
    fig.suptitle("Effect of SMOTE on Training Partition", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, "eda_smote_effect.png")
    plt.close(fig)


def plot_eda(df: pd.DataFrame):
    """Full EDA suite."""
    target_col = "default payment next month"

    # 1. Default rate by PAY_0
    fig, ax = plt.subplots(figsize=(14, 5))
    pay0 = df.groupby("PAY_0")[target_col].mean().reset_index()
    bars = ax.bar(pay0["PAY_0"].astype(str), pay0[target_col] * 100,
                  color="royalblue", edgecolor="white")
    for bar, val in zip(bars, pay0[target_col] * 100):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("PAY_0 (Most Recent Repayment Status)", fontsize=11)
    ax.set_ylabel("Default Rate (%)", fontsize=11)
    ax.set_title("Default Rate by Recent Payment Status (PAY_0)",
                 fontsize=13, fontweight="bold", color="darkred")
    sns.despine(ax=ax)
    save_figure(fig, "eda_default_rate_by_pay0.png")
    plt.close(fig)

    # 2. Avg bill vs avg payment
    fig, ax = plt.subplots(figsize=(8, 5))
    avg_bill = df["BILL_AMT1"].mean()
    avg_pay  = df["PAY_AMT1"].mean()
    bars = ax.bar(["Avg Bill (Sep 2005)", "Avg Payment (Sep 2005)"],
                  [avg_bill, avg_pay],
                  color=["#DD8452", "#4C72B0"], edgecolor="white", width=0.5)
    for bar, val in zip(bars, [avg_bill, avg_pay]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                f"NT${val:,.0f}", ha="center", va="bottom", fontsize=11)
    ax.set_title("Average Bill vs Average Payment (Sep 2005)", fontsize=13, fontweight="bold")
    ax.set_ylabel("NT Dollar")
    sns.despine(ax=ax)
    save_figure(fig, "eda_avg_bill_vs_payment.png")
    plt.close(fig)

    # 3. Correlation heatmap (31 features if available, else original)
    fig, ax = plt.subplots(figsize=(16, 12))
    num_df = df.select_dtypes(include=[np.number]).drop(
        columns=["ID", target_col], errors="ignore")
    sns.heatmap(num_df.corr(), cmap="coolwarm", annot=False,
                linewidths=0.2, ax=ax, cbar_kws={"shrink": 0.75})
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    save_figure(fig, "eda_correlation_heatmap.png")
    plt.close(fig)

    # 4. Age distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    for val, label, color in [(0, "No Default", "#4C72B0"), (1, "Default", "#DD8452")]:
        ax.hist(df[df[target_col] == val]["AGE"], bins=30,
                alpha=0.6, color=color, label=label, edgecolor="white")
    ax.set_xlabel("Age"); ax.set_ylabel("Count")
    ax.set_title("Age Distribution by Default Status", fontsize=13, fontweight="bold")
    ax.legend(); sns.despine(ax=ax)
    save_figure(fig, "eda_age_distribution.png")
    plt.close(fig)

    # 5. Credit limit distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    for val, label, color in [(0, "No Default", "#4C72B0"), (1, "Default", "#DD8452")]:
        ax.hist(df[df[target_col] == val]["LIMIT_BAL"], bins=40,
                alpha=0.6, color=color, label=label, edgecolor="white")
    ax.set_xlabel("Credit Limit (NT$)"); ax.set_ylabel("Count")
    ax.set_title("Credit Limit Distribution by Default Status", fontsize=13, fontweight="bold")
    ax.legend(); sns.despine(ax=ax)
    save_figure(fig, "eda_credit_limit_distribution.png")
    plt.close(fig)

    print("[plot_eda] All EDA figures saved.")


# ── Model evaluation plots ────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, model_name: str = "Model"):
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Default", "Default"],
                yticklabels=["No Default", "Default"],
                ax=ax, linewidths=0.5, annot_kws={"size": 13})
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(f"Confusion Matrix\n{model_name}", fontsize=12, fontweight="bold")
    fname = f"confusion_matrix_{model_name.replace(' ', '_').replace('+', 'plus')}.png"
    save_figure(fig, fname)
    plt.close(fig)
    return cm


def plot_roc_curves(y_true, models_probs: dict):
    """Overlay ROC curves for all models (Fig. 8 of paper)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for (name, y_prob), color in zip(models_probs.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, lw=2, color=color, label=f"{name} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=12)
    ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    sns.despine(ax=ax)
    save_figure(fig, "roc_curves.png")
    plt.close(fig)


def plot_pr_curves(y_true, models_probs: dict):
    """Precision-Recall curves (Fig. 9 of paper) — more informative under imbalance."""
    baseline = y_true.mean()
    fig, ax  = plt.subplots(figsize=(8, 6))
    colors   = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for (name, y_prob), color in zip(models_probs.items(), colors):
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        ax.plot(rec, prec, lw=2, color=color, label=f"{name} (AP={ap:.4f})")
    ax.axhline(baseline, color="gray", linestyle="--", lw=1,
               label=f"No-skill baseline ({baseline:.3f})")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves — All Models", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    sns.despine(ax=ax)
    save_figure(fig, "pr_curves.png")
    plt.close(fig)


def plot_model_comparison(results_list: list, title="Advanced Model Comparison (All Metrics)"):
    """7-metric grouped bar chart (Fig. 6 of paper)."""
    df = pd.DataFrame(results_list)
    metrics = [c for c in ["accuracy", "precision", "recall", "f1",
                            "roc_auc", "pr_auc", "balanced_accuracy"]
               if c in df.columns]
    df_melt = df.melt(id_vars="model", value_vars=metrics,
                      var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(13, 6))
    palette = sns.color_palette("Set2", len(metrics))
    sns.barplot(data=df_melt, x="model", y="Score", hue="Metric",
                palette=palette, ax=ax, edgecolor="white")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Model", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(title="Metric", fontsize=9, title_fontsize=9, loc="lower right")
    plt.xticks(rotation=15, ha="right")
    sns.despine(ax=ax)
    save_figure(fig, "model_comparison.png")
    plt.close(fig)


def plot_baseline_vs_advanced(baseline_results: list, advanced_results: list):
    """Fig. 10 of paper — baseline vs advanced models."""
    all_res  = baseline_results + advanced_results
    df       = pd.DataFrame(all_res)
    metrics  = [c for c in ["accuracy", "precision", "recall", "f1"] if c in df.columns]
    df_melt  = df.melt(id_vars="model", value_vars=metrics,
                       var_name="Metric", value_name="Score")
    n_base   = len(baseline_results)
    n_adv    = len(advanced_results)
    fig, ax  = plt.subplots(figsize=(14, 6))
    palette  = {"accuracy": "#1f77b4", "precision": "#ff7f0e",
                "recall":   "#2ca02c", "f1":        "#d62728"}
    sns.barplot(data=df_melt, x="model", y="Score", hue="Metric",
                palette=palette, ax=ax, edgecolor="white")
    # divider between baseline and advanced
    ax.axvline(n_base - 0.5, color="black", linestyle="--", linewidth=1.5)
    ax.text(n_base * 0.5 - 0.5, 0.98, "Baseline Models",
            ha="center", va="top", fontsize=10, color="gray", transform=ax.get_xaxis_transform())
    ax.text(n_base + n_adv * 0.5 - 0.5, 0.98, "Advanced Models",
            ha="center", va="top", fontsize=10, color="gray", transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Model", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Baseline vs Advanced Models", fontsize=13, fontweight="bold")
    ax.legend(title="Metric", fontsize=9)
    plt.xticks(rotation=20, ha="right")
    sns.despine(ax=ax)
    save_figure(fig, "baseline_vs_advanced.png")
    plt.close(fig)


def plot_feature_importance(importances: np.ndarray, feature_names: list,
                            model_name: str = "Model", top_n: int = 20):
    """Horizontal bar chart of top-N feature importances."""
    imp  = pd.Series(importances, index=feature_names).sort_values(ascending=True)
    top  = imp.tail(top_n)
    # colour engineered features differently
    from src.data_preprocessing import ENGINEERED_COLS
    colors = ["#DD8452" if f in ENGINEERED_COLS else "#4C72B0" for f in top.index]
    fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.38)))
    ax.barh(top.index, top.values, color=colors, edgecolor="white")
    ax.set_xlabel("Importance", fontsize=11)
    ax.set_title(f"Feature Importance — {model_name}\n"
                 f"(orange = engineered feature)", fontsize=12, fontweight="bold")
    # legend
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#DD8452", label="Engineered"),
                        Patch(color="#4C72B0", label="Original")],
              fontsize=9, loc="lower right")
    sns.despine(ax=ax)
    fname = f"feature_importance_{model_name.replace(' ', '_').replace('+', 'plus')}.png"
    save_figure(fig, fname)
    plt.close(fig)


def plot_shap_summary(shap_values, X_sample: pd.DataFrame, model_name: str):
    """SHAP beeswarm summary plot for tree models (Fig. 11/12 of paper)."""
    try:
        import shap
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, show=False,
                          max_display=20, plot_size=None)
        plt.title(f"SHAP Summary — {model_name}", fontsize=13, fontweight="bold")
        fname = f"shap_summary_{model_name.replace(' ', '_').replace('+', 'plus')}.png"
        save_figure(plt.gcf(), fname)
        plt.close("all")
        print(f"  [SHAP] Summary plot saved for {model_name}")
    except Exception as e:
        print(f"  [SHAP] Could not plot for {model_name}: {e}")


def plot_tabnet_importance(importance_dict: dict):
    """Fig. 13 of paper — TabNet native attention-mask importance."""
    top15 = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:15]
    feats = [x[0] for x in top15]
    vals  = [x[1] for x in top15]

    try:
        from src.data_preprocessing import ENGINEERED_COLS
        colors = ["#DD8452" if f in ENGINEERED_COLS else "#4C72B0" for f in feats]
    except Exception:
        colors = ["#4C72B0"] * len(feats)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(feats[::-1], vals[::-1], color=colors[::-1], edgecolor="white")
    ax.set_xlabel("Importance (attention-mask mass)", fontsize=11)
    ax.set_title("TabNet Feature Importance (Top 15)", fontsize=12, fontweight="bold")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#DD8452", label="Engineered"),
                        Patch(color="#4C72B0", label="Original")],
              fontsize=9)
    sns.despine(ax=ax)
    save_figure(fig, "tabnet_feature_importance.png")
    plt.close(fig)
    print("  [TabNet] Feature importance plot saved.")
