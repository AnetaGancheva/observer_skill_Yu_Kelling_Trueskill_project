"""
Evaluation Module for Observer Skill Models

Provides evaluation metrics, calibration plots, and statistical tests for both
TrueSkill and Yu+Kelling models.

Author: eBird Observer Skill Analysis Project
Date: November 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Optional, Dict, List
from pathlib import Path
from scipy.stats import chi2
from sklearn.metrics import (
    log_loss, roc_curve, roc_auc_score, 
    precision_recall_curve, average_precision_score
)

sns.set_style("whitegrid")


def calibration_plot(
    df_preds: pd.DataFrame,
    n_bins: int = 10,
    title: str = "Calibration Plot",
    save_path: Optional[str] = None
) -> Tuple[plt.Figure, float, float]:
    """
    Create calibration (reliability) plot and compute Brier score and log-loss.
    
    Args:
        df_preds: DataFrame with 'y_true' and 'pA' (predicted prob) columns
        n_bins: Number of bins for calibration
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        Tuple of (figure, brier_score, log_loss_value)
    """
    if df_preds.empty:
        print("No predictions to calibrate.")
        return None, np.nan, np.nan
    
    y = df_preds["y_true"].values.astype(float)
    p = df_preds["pA"].values.astype(float)

    # Metrics
    brier = np.mean((p - y) ** 2)
    try:
        ll = log_loss(y, p, labels=[0, 1])
    except ValueError:
        ll = np.nan

    # Bins
    bins = np.linspace(0, 1, n_bins+1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins-1)
    bin_centers, emp_rates, counts = [], [], []
    
    for b in range(n_bins):
        mask = (idx == b)
        if mask.any():
            bin_centers.append(0.5*(bins[b]+bins[b+1]))
            emp_rates.append(float(y[mask].mean()))
            counts.append(int(mask.sum()))
    
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot([0, 1], [0, 1], linestyle="--", color='gray', label='Perfect calibration')
    ax.plot(bin_centers, emp_rates, marker="o", markersize=8, linewidth=2, 
            color='steelblue', label='Observed')
    
    ax.set_xlabel("Predicted Probability", fontsize=12, fontweight='bold')
    ax.set_ylabel("Observed Frequency", fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)
    
    # Add text box with metrics
    textstr = f'Brier Score: {brier:.4f}\nLog-loss: {ll:.4f}\nn = {len(p):,}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=props)
    
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    print(f"Brier score: {brier:.4f}   |   Log-loss: {ll:.4f}   |   n={len(p)}")
    
    return fig, brier, ll


def plot_roc_pr(
    df_preds: pd.DataFrame,
    title_prefix: str = "",
    save_path_roc: Optional[str] = None,
    save_path_pr: Optional[str] = None
) -> Tuple[plt.Figure, plt.Figure, float, float]:
    """
    Plot ROC and Precision-Recall curves.
    
    Args:
        df_preds: DataFrame with 'y_true' and 'pA' columns
        title_prefix: Prefix for plot titles
        save_path_roc: Optional path to save ROC figure
        save_path_pr: Optional path to save PR figure
        
    Returns:
        Tuple of (roc_fig, pr_fig, auc, average_precision)
    """
    if df_preds.empty:
        print("No predictions for ROC/PR.")
        return None, None, np.nan, np.nan
    
    y = df_preds["y_true"].values.astype(int)
    p = df_preds["pA"].values.astype(float)

    # ROC
    auc = roc_auc_score(y, p) if (y.sum() > 0 and y.sum() < len(y)) else np.nan
    fpr, tpr, _ = roc_curve(y, p)
    
    fig_roc, ax_roc = plt.subplots(figsize=(8, 7))
    ax_roc.plot([0, 1], [0, 1], "--", color='gray', label='Random')
    ax_roc.plot(fpr, tpr, linewidth=2.5, color='steelblue', label=f'Model (AUC={auc:.3f})')
    ax_roc.set_xlabel("False Positive Rate", fontsize=12, fontweight='bold')
    ax_roc.set_ylabel("True Positive Rate", fontsize=12, fontweight='bold')
    ax_roc.set_title(f"{title_prefix}ROC Curve", fontsize=14, fontweight='bold')
    ax_roc.grid(True, alpha=0.3)
    ax_roc.legend(fontsize=11)
    plt.tight_layout()
    
    if save_path_roc:
        fig_roc.savefig(save_path_roc, dpi=300, bbox_inches='tight')

    # PR
    ap = average_precision_score(y, p) if y.sum() > 0 else np.nan
    precision, recall, _ = precision_recall_curve(y, p)
    
    fig_pr, ax_pr = plt.subplots(figsize=(8, 7))
    ax_pr.plot(recall, precision, linewidth=2.5, color='steelblue', 
               label=f'Model (AP={ap:.3f})')
    ax_pr.set_xlabel("Recall", fontsize=12, fontweight='bold')
    ax_pr.set_ylabel("Precision", fontsize=12, fontweight='bold')
    ax_pr.set_title(f"{title_prefix}Precision-Recall Curve", fontsize=14, fontweight='bold')
    ax_pr.grid(True, alpha=0.3)
    ax_pr.legend(fontsize=11)
    plt.tight_layout()

    plt.show()
    
    if save_path_pr:
        fig_pr.savefig(save_path_pr, dpi=300, bbox_inches='tight')
    
    return fig_roc, fig_pr, auc, ap


def hosmer_lemeshow_test(
    df_preds: pd.DataFrame, 
    g: int = 10
) -> Tuple[float, float]:
    """
    Hosmer-Lemeshow goodness-of-fit test for calibration.
    
    Args:
        df_preds: DataFrame with 'y_true' and 'pA' columns
        g: Number of groups (default: 10)
        
    Returns:
        Tuple of (chi2_stat, p_value)
        Smaller p-value indicates miscalibration
    """
    if df_preds.empty:
        print("No predictions for HL test.")
        return (np.nan, np.nan)
    
    y = df_preds["y_true"].values.astype(int)
    p = df_preds["pA"].values.astype(float)
    
    # Sort by p and split into g groups
    order = np.argsort(p)
    y, p = y[order], p[order]
    groups = np.array_split(np.arange(len(p)), g)
    
    chisq = 0.0
    for idx in groups:
        yi, pi = y[idx], p[idx]
        n = len(idx)
        if n == 0:
            continue
        o = yi.sum()
        e = pi.sum()
        var = np.maximum(e * (1 - e / n), 1e-9)
        chisq += (o - e)**2 / var
    
    df = g - 2
    pval = 1 - chi2.cdf(chisq, df)
    
    print(f"Hosmer–Lemeshow: χ²={chisq:.2f}, df={df}, p={pval:.4f}")
    
    return float(chisq), float(pval)


def paired_bootstrap_metric_diff(
    df_preds: pd.DataFrame,
    metric: str = "brier",
    baseline: str = "p0.5",
    n_boot: int = 2000,
    random_state: Optional[int] = None
) -> Tuple[float, Tuple[float, float]]:
    """
    Bootstrap confidence interval for metric difference: Model - Baseline.
    
    Args:
        df_preds: DataFrame with 'y_true' and 'pA' columns
        metric: "brier" or "logloss"
        baseline: "p0.5" (0.5 baseline) or "prev" (prevalence baseline)
        n_boot: Number of bootstrap samples
        random_state: Random seed
        
    Returns:
        Tuple of (mean_diff, (low_CI, high_CI))
        Negative diff means model is better (lower error)
    """
    assert metric in {"brier", "logloss"}
    assert baseline in {"p0.5", "prev"}
    
    if df_preds.empty:
        return (np.nan, (np.nan, np.nan))
    
    y = df_preds["y_true"].values.astype(int)
    p = df_preds["pA"].values.astype(float)
    
    if baseline == "p0.5":
        pb = np.full_like(p, 0.5, dtype=float)
    else:
        prev = y.mean() if y.size else 0.5
        pb = np.full_like(p, prev, dtype=float)

    def loss(pred):
        if metric == "brier":
            return np.mean((pred - y) ** 2)
        else:
            return log_loss(y, np.clip(pred, 1e-9, 1-1e-9), labels=[0, 1])

    ts_loss = loss(p)
    bl_loss = loss(pb)
    diff_obs = ts_loss - bl_loss

    rng = np.random.default_rng(random_state)
    diffs = []
    n = len(y)
    
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(loss(p[idx]) - loss(pb[idx]))
    
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    
    print(f"{metric.upper()} diff (Model - {baseline}): {diff_obs:.4f} "
          f"[{lo:.4f}, {hi:.4f}]  (n={n})")
    
    return float(diff_obs), (float(lo), float(hi))


def create_evaluation_summary(
    df_preds: pd.DataFrame,
    output_dir: str,
    title_prefix: str = ""
) -> Dict[str, any]:
    """
    Create comprehensive evaluation summary with all metrics and plots.
    
    Args:
        df_preds: DataFrame with 'y_true' and 'pA' columns
        output_dir: Directory to save plots
        title_prefix: Prefix for plot titles
        
    Returns:
        Dictionary with all metrics
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    results = {}
    
    # Calibration plot
    fig_cal, brier, ll = calibration_plot(
        df_preds,
        title=f"{title_prefix}Calibration Plot",
        save_path=f"{output_dir}/calibration.png"
    )
    results['brier_score'] = brier
    results['log_loss'] = ll
    
    # ROC and PR curves
    fig_roc, fig_pr, auc, ap = plot_roc_pr(
        df_preds,
        title_prefix=title_prefix,
        save_path_roc=f"{output_dir}/roc_curve.png",
        save_path_pr=f"{output_dir}/pr_curve.png"
    )
    results['auc'] = auc
    results['average_precision'] = ap
    
    # Hosmer-Lemeshow test
    hl_stat, hl_pval = hosmer_lemeshow_test(df_preds)
    results['hl_statistic'] = hl_stat
    results['hl_pvalue'] = hl_pval
    
    # Bootstrap comparisons
    brier_diff, brier_ci = paired_bootstrap_metric_diff(
        df_preds, metric="brier", baseline="p0.5"
    )
    results['brier_diff_vs_0.5'] = brier_diff
    results['brier_ci_vs_0.5'] = brier_ci
    
    ll_diff, ll_ci = paired_bootstrap_metric_diff(
        df_preds, metric="logloss", baseline="p0.5"
    )
    results['logloss_diff_vs_0.5'] = ll_diff
    results['logloss_ci_vs_0.5'] = ll_ci
    
    print(f"\nEvaluation summary saved to {output_dir}/")
    
    return results



def build_trueskill_yu_alignment(
    ts_results: dict,
    yk_results: dict,
    location_name: str,
) -> pd.DataFrame:
    """
    Build a comparison table aligning TrueSkill clusters and Yu-Kelling clusters
    for observers present in both models for a given location.

    Parameters
    ----------
    ts_results : dict
        Dict of TrueSkill results per location: ts_results[loc]['ratings'] must
        contain columns 'observer', 'conservative' and 'ts_cluster'.
    yk_results : dict
        Dict of Yu-Kelling results per location: yk_results[loc] must contain
        'train_ids' and 'best_result' with 'cluster_assignments' and 'params'.
    location_name : str
        Location key.

    Returns
    -------
    df : pd.DataFrame
        Columns:
        - 'observer'
        - 'conservative'
        - 'ts_cluster'
        - 'yk_cluster'
    """
    # -------------------------
    # TrueSkill side
    # -------------------------
    ts_ratings = ts_results[location_name]["ratings"]
    if "ts_cluster" not in ts_ratings.columns:
        raise ValueError(
            "TrueSkill ratings do not contain 'ts_cluster'. "
            "Run cluster_trueskill_ratings_gmm first."
        )

    ts_df = ts_ratings[["observer", "conservative", "ts_cluster"]].copy()

    # -------------------------
    # Yu-Kelling side
    # -------------------------
    yk_loc = yk_results[location_name]
    yk_best = yk_loc["best_result"]

    # IMPORTANT: cluster_assignments are only for TRAIN observers
    train_ids = np.asarray(yk_loc["train_ids"])
    cluster_assignments = np.asarray(yk_best.cluster_assignments)

    if len(train_ids) != len(cluster_assignments):
        raise ValueError(
            f"Length mismatch for Yu+Kelling data at '{location_name}': "
            f"len(train_ids)={len(train_ids)} vs "
            f"len(cluster_assignments)={len(cluster_assignments)}"
        )

    yk_df = pd.DataFrame(
        {
            "observer": train_ids,
            "yk_cluster_raw": cluster_assignments,
        }
    )

    # Order Yu-K clusters by SAC slope (high to low), like in the Yu viz
    slopes = yk_best.params.beta[:, 1]  # shape (K, 2) -> column 1 is slope
    sorted_idx = np.argsort(slopes)[::-1]  # highest slope first
    mapping_yk = {old: new for new, old in enumerate(sorted_idx)}
    yk_df["yk_cluster"] = yk_df["yk_cluster_raw"].map(mapping_yk)

    # -------------------------
    # Inner join on observer -> only observers present in BOTH models
    # (and only those that were in Yu-Kelling TRAIN set)
    # -------------------------
    merged = ts_df.merge(
        yk_df[["observer", "yk_cluster"]],
        on="observer",
        how="inner",
    )

    return merged


def plot_kelling_by_yu_cluster(
    comp_df: pd.DataFrame,
    location_name: str,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Visualize Kelling SAC indices by Yu skill cluster for a single location.

    Shows:
      - Boxplot / violin plot of Kelling SAC by Yu cluster
      - Overlaid jittered points
      - Mean SAC per cluster as an inset line plot.
    """
    df = comp_df.copy()
    if df.empty:
        raise ValueError(f"No data to plot for {location_name}")

    # Ensure cluster is categorical, ordered by mean Kelling SAC
    cluster_order = (
        df.groupby("yu_cluster")["kelling_sac"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    df["yu_cluster_cat"] = pd.Categorical(df["yu_cluster"], categories=cluster_order, ordered=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    sns.violinplot(
        data=df,
        x="yu_cluster_cat",
        y="kelling_sac",
        inner=None,
        ax=ax,
    )
    sns.stripplot(
        data=df,
        x="yu_cluster_cat",
        y="kelling_sac",
        ax=ax,
        color="black",
        alpha=0.5,
        size=3,
    )
    ax.set_xlabel("Yu cluster (ordered by mean Kelling SAC)")
    ax.set_ylabel("Kelling SAC index")
    ax.set_title(f"{location_name}: Kelling scores by Yu cluster")

    # Mean ± std per cluster
    ax2 = axes[1]
    stats = (
        df.groupby("yu_cluster_cat")["kelling_sac"]
        .agg(["mean", "median", "std", "count"])
        .reset_index()
    )
    ax2.errorbar(
        x=range(len(stats)),
        y=stats["mean"],
        yerr=stats["std"],
        fmt="-o",
    )
    ax2.set_xticks(range(len(stats)))
    ax2.set_xticklabels([f"C{int(c)+1}" for c in stats["yu_cluster_cat"]])
    ax2.set_xlabel("Yu cluster")
    ax2.set_ylabel("Mean Kelling SAC ± SD")
    ax2.set_title("Cluster-level Kelling skill")

    plt.suptitle(f"Yu clusters vs Kelling SAC – {location_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig