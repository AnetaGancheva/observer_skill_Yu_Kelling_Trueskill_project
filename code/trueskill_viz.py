"""
Visualization Module for TrueSkill Model

Creates comprehensive plots for TrueSkill rating analysis:
- Leaderboards
- Uncertainty vs skill plots
- Skill trajectories over time
- Flyway comparisons

Author: eBird Observer Skill Analysis Project
Date: November 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any
from matplotlib.figure import Figure
from pathlib import Path

sns.set_style("whitegrid")


def plot_conservative_hist(
    ratings_df: pd.DataFrame, 
    bins: int = 40, 
    title: str = "Conservative Skill Score Distribution",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot histogram of conservative scores (μ - 3σ).
    
    Args:
        ratings_df: DataFrame with 'conservative' column
        bins: Number of histogram bins
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    vals = ratings_df["conservative"].dropna().values
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(vals, bins=bins, edgecolor='black', alpha=0.7, color='steelblue')
    ax.axvline(0, linestyle="--", color='red', linewidth=2, label='Baseline (0)')
    ax.axvline(np.median(vals), linestyle="--", color='green', linewidth=2, 
               label=f'Median ({np.median(vals):.1f})')
    
    ax.set_xlabel("Conservative Score (μ − 3σ)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Count", fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_leaderboard(
    ratings_df: pd.DataFrame,
    top_n: int = 15,
    title: str = "Top Observers by Conservative Score",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot horizontal bar chart of top N observers.
    
    Args:
        ratings_df: DataFrame with 'observer', 'conservative' columns
        top_n: Number of top observers to show
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    tab = ratings_df.sort_values(["conservative", "mu"], ascending=False).head(top_n)
    
    fig, ax = plt.subplots(figsize=(10, max(6, 0.4*len(tab))))
    y = np.arange(len(tab))
    
    ax.barh(y, tab["conservative"].values, color='steelblue', alpha=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(tab["observer"].astype(str).values)
    ax.invert_yaxis()
    ax.set_xlabel("Conservative Score (μ − 3σ)", fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_uncertainty_vs_skill(
    ratings_df: pd.DataFrame,
    title: str = "Skill Uncertainty vs Mean Skill",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Scatter plot of σ (uncertainty) vs μ (skill).
    
    Point size represents number of checklists.
    
    Args:
        ratings_df: DataFrame with 'mu', 'sigma', 'n_checklists' columns
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    tab = ratings_df.copy()
    sizes = 10 + 2.0 * tab["n_checklists"].fillna(0).astype(float).pow(0.5)
    
    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(tab["mu"], tab["sigma"], s=sizes, alpha=0.6, 
                         c=tab["n_checklists"], cmap='viridis', edgecolors='black', linewidth=0.5)
    
    ax.set_xlabel("μ (skill mean)", fontsize=12, fontweight='bold')
    ax.set_ylabel("σ (skill uncertainty)", fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Number of Checklists', fontsize=11)
    
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_flyway_comparison(
    results: Dict[str, dict],
    location: str,
    title: Optional[str] = None,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Boxplot comparison of conservative scores across flyways.
    
    Args:
        results: Dictionary mapping flyway to results dict
        location: Location name for title
        title: Optional custom title
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    groups = results.get(location, {})
    if not groups:
        print(f"No results for {location}")
        return None
    
    fig, ax = plt.subplots(figsize=(10, 6))
    xs = []
    labels = []
    
    for group, payload in groups.items():
        tab = payload["ratings"]
        if not tab.empty:
            xs.append(tab["conservative"].values)
            labels.append(group)
    
    if not xs:
        print("No rating tables to compare.")
        return None
    
    bp = ax.boxplot(xs, labels=labels, vert=True, showfliers=False, patch_artist=True,
                     boxprops=dict(facecolor='lightblue', alpha=0.7))
    
    ax.set_ylabel("Conservative Score (μ − 3σ)", fontsize=12, fontweight='bold')
    ax.set_xlabel("Flyway", fontsize=12, fontweight='bold')
    ax.set_title(title or f"{location}: Conservative Score by Flyway", 
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_skill_trajectories(
    matches: pd.DataFrame,
    observer_ids: List[str],
    ratings_mu: Dict[str, float],
    ratings_sigma: Dict[str, float],
    mu0: float = 25.0,
    title: str = "Observer Skill Trajectories",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot skill (μ) over time for selected observers.
    
    Args:
        matches: DataFrame with match history
        observer_ids: List of observer IDs to plot
        ratings_mu: Final skill means
        ratings_sigma: Final skill sigmas
        mu0: Initial skill mean
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    # Track skill over time
    tracks = {pid: {"t": [], "mu": []} for pid in observer_ids}
    
    # Sort matches by time
    matches = matches.sort_values("event_time").reset_index(drop=True)
    
    # Simplified: just show final values at last match time
    # (Full trajectory would require re-running TrueSkill updates)
    for pid in observer_ids:
        if pid in ratings_mu:
            last_time = matches[
                (matches['A'] == pid) | (matches['B'] == pid)
            ]['event_time'].max()
            
            if pd.notna(last_time):
                tracks[pid]["t"].append(last_time)
                tracks[pid]["mu"].append(ratings_mu[pid])
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    for pid in observer_ids:
        if len(tracks[pid]["t"]) > 0:
            ax.scatter(tracks[pid]["t"], tracks[pid]["mu"], label=str(pid), s=100)
            ax.axhline(tracks[pid]["mu"][0], linestyle='--', alpha=0.3)
    
    ax.set_xlabel("Time", fontsize=12, fontweight='bold')
    ax.set_ylabel("μ (skill)", fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig



# ====
# Location Comparison Visualizations
# ====

def plot_location_comparison_distributions(
    results_dict: Dict[str, Dict],
    bins: int = 30,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Compare conservative score distributions across locations.
    
    Args:
        results_dict: Dictionary mapping location names to model results
        bins: Number of histogram bins
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    n_locations = len(results_dict)
    fig, axes = plt.subplots(1, n_locations, figsize=(6*n_locations, 5), sharey=True)
    
    if n_locations == 1:
        axes = [axes]
    
    for idx, (loc_name, results) in enumerate(results_dict.items()):
        ax = axes[idx]
        ratings = results['ratings']
        vals = ratings['conservative'].dropna().values
        
        ax.hist(vals, bins=bins, edgecolor='black', alpha=0.7, color='steelblue')
        ax.axvline(0, linestyle="--", color='red', linewidth=2, label='Baseline (0)')
        ax.axvline(np.median(vals), linestyle="--", color='green', linewidth=2, 
                   label=f'Median ({np.median(vals):.1f})')
        
        ax.set_xlabel("Conservative Score (μ − 3σ)", fontsize=11, fontweight='bold')
        if idx == 0:
            ax.set_ylabel("Count", fontsize=11, fontweight='bold')
        ax.set_title(f'{loc_name}\n(n={len(vals):,})', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Conservative Score Distributions: Location Comparison', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_location_comparison_boxplot(
    results_dict: Dict[str, Dict],
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Boxplot comparison of conservative scores across locations.
    
    Args:
        results_dict: Dictionary mapping location names to model results
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    location_names = []
    score_data = []
    
    for loc_name, results in results_dict.items():
        ratings = results['ratings']
        scores = ratings['conservative'].dropna().values
        location_names.append(loc_name)
        score_data.append(scores)
    
    bp = ax.boxplot(score_data, labels=location_names, vert=True, 
                    showfliers=False, patch_artist=True,
                    boxprops=dict(facecolor='lightblue', alpha=0.7))
    
    ax.axhline(0, linestyle='--', color='red', linewidth=2, alpha=0.5, label='Baseline (0)')
    ax.set_ylabel("Conservative Score (μ − 3σ)", fontsize=12, fontweight='bold')
    ax.set_xlabel("Location", fontsize=12, fontweight='bold')
    ax.set_title('Conservative Score Distribution by Location', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend()
    
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_location_comparison_summary_stats(
    results_dict: Dict[str, Dict],
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Compare summary statistics across locations.
    
    Args:
        results_dict: Dictionary mapping location names to model results
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    location_names = list(results_dict.keys())
    x = np.arange(len(location_names))
    
    # Collect statistics
    stats_data = {
        'mean_conservative': [],
        'median_conservative': [],
        'mean_mu': [],
        'mean_sigma': []
    }
    
    for loc_name in location_names:
        ratings = results_dict[loc_name]['ratings']
        stats_data['mean_conservative'].append(ratings['conservative'].mean())
        stats_data['median_conservative'].append(ratings['conservative'].median())
        stats_data['mean_mu'].append(ratings['mu'].mean())
        stats_data['mean_sigma'].append(ratings['sigma'].mean())
    
    # Plot 1: Mean conservative score
    ax = axes[0]
    bars = ax.bar(x, stats_data['mean_conservative'], color='steelblue', alpha=0.8)
    ax.axhline(0, linestyle='--', color='red', linewidth=2, alpha=0.5)
    ax.set_xlabel('Location', fontsize=11, fontweight='bold')
    ax.set_ylabel('Mean Conservative Score', fontsize=11, fontweight='bold')
    ax.set_title('Mean Conservative Score by Location', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(location_names, rotation=15, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Median conservative score
    ax = axes[1]
    bars = ax.bar(x, stats_data['median_conservative'], color='seagreen', alpha=0.8)
    ax.axhline(0, linestyle='--', color='red', linewidth=2, alpha=0.5)
    ax.set_xlabel('Location', fontsize=11, fontweight='bold')
    ax.set_ylabel('Median Conservative Score', fontsize=11, fontweight='bold')
    ax.set_title('Median Conservative Score by Location', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(location_names, rotation=15, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Mean mu (skill)
    ax = axes[2]
    bars = ax.bar(x, stats_data['mean_mu'], color='coral', alpha=0.8)
    ax.axhline(25.0, linestyle='--', color='red', linewidth=2, alpha=0.5, label='Initial μ₀')
    ax.set_xlabel('Location', fontsize=11, fontweight='bold')
    ax.set_ylabel('Mean μ (skill)', fontsize=11, fontweight='bold')
    ax.set_title('Mean Skill Level by Location', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(location_names, rotation=15, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend()
    
    # Plot 4: Mean sigma (uncertainty)
    ax = axes[3]
    bars = ax.bar(x, stats_data['mean_sigma'], color='mediumpurple', alpha=0.8)
    ax.axhline(25.0/3.0, linestyle='--', color='red', linewidth=2, alpha=0.5, label='Initial σ₀')
    ax.set_xlabel('Location', fontsize=11, fontweight='bold')
    ax.set_ylabel('Mean σ (uncertainty)', fontsize=11, fontweight='bold')
    ax.set_title('Mean Uncertainty by Location', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(location_names, rotation=15, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend()
    
    plt.suptitle('TrueSkill Summary Statistics: Location Comparison', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_location_comparison_top_observers(
    results_dict: Dict[str, Dict],
    top_n: int = 10,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Compare top observers across locations.
    
    Args:
        results_dict: Dictionary mapping location names to model results
        top_n: Number of top observers to show per location
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    n_locations = len(results_dict)
    fig, axes = plt.subplots(1, n_locations, figsize=(5*n_locations, 8))
    
    if n_locations == 1:
        axes = [axes]
    
    for idx, (loc_name, results) in enumerate(results_dict.items()):
        ax = axes[idx]
        ratings = results['ratings']
        top_ratings = ratings.sort_values('conservative', ascending=False).head(top_n)
        
        y = np.arange(len(top_ratings))
        ax.barh(y, top_ratings['conservative'].values, color='steelblue', alpha=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(top_ratings['observer'].astype(str).values, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel('Conservative Score (μ − 3σ)', fontsize=10, fontweight='bold')
        ax.set_title(f'Top {top_n} Observers\n{loc_name}', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
    
    plt.suptitle('Top Observers by Location', fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_clustering_comparison(
    trueskill_results: Dict[str, Dict],
    yu_kelling_results: Dict[str, Dict],
    location_name: str,
    n_clusters: int = 3,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Compare TrueSkill clusters with Yu-Kelling clusters for a location.
    
    Args:
        trueskill_results: TrueSkill results for the location
        yu_kelling_results: Yu-Kelling results for the location
        location_name: Name of the location
        n_clusters: Number of clusters to create from TrueSkill scores
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    from sklearn.cluster import KMeans
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # TrueSkill clusters
    ax = axes[0]
    ts_ratings = trueskill_results['ratings'].copy()
    
    # Cluster TrueSkill scores using KMeans
    X = ts_ratings[['conservative']].values
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    ts_ratings['cluster'] = kmeans.fit_predict(X)
    
    # Sort clusters by mean conservative score
    cluster_means = ts_ratings.groupby('cluster')['conservative'].mean().sort_values(ascending=False)
    cluster_mapping = {old: new for new, old in enumerate(cluster_means.index)}
    ts_ratings['cluster'] = ts_ratings['cluster'].map(cluster_mapping)
    
    colors = plt.cm.Set1(np.linspace(0, 1, n_clusters))
    
    for cluster_id in range(n_clusters):
        cluster_data = ts_ratings[ts_ratings['cluster'] == cluster_id]
        ax.scatter(cluster_data['mu'], cluster_data['sigma'], 
                   s=50, alpha=0.6, c=[colors[cluster_id]], 
                   label=f'Cluster {cluster_id+1} (n={len(cluster_data)})',
                   edgecolors='black', linewidth=0.5)
    
    ax.set_xlabel('μ (skill mean)', fontsize=12, fontweight='bold')
    ax.set_ylabel('σ (skill uncertainty)', fontsize=12, fontweight='bold')
    ax.set_title(f'TrueSkill Clusters (K={n_clusters})\n{location_name}', 
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Yu-Kelling clusters
    ax = axes[1]
    yk_result = yu_kelling_results['best_result']
    yk_params = yk_result.params
    cluster_assignments = yk_result.cluster_assignments
    observer_data = yu_kelling_results['observer_data']
    K_yk = len(yk_params.pi)
    
    # Calculate average species and duration for each observer
    avg_species = []
    avg_duration = []
    clusters = []
    
    for i, (X, Y) in enumerate(observer_data):
        avg_duration.append(np.mean(X))
        avg_species.append(np.mean(Y))
        clusters.append(cluster_assignments[i])
    
    # Sort clusters by slope
    cluster_slopes = yk_params.beta[:, 1]
    sorted_clusters = np.argsort(cluster_slopes)[::-1]
    cluster_mapping_yk = {old: new for new, old in enumerate(sorted_clusters)}
    clusters = [cluster_mapping_yk[c] for c in clusters]
    
    colors_yk = plt.cm.Set1(np.linspace(0, 1, K_yk))
    
    for cluster_id in range(K_yk):
        mask = np.array(clusters) == cluster_id
        ax.scatter(np.array(avg_duration)[mask], np.array(avg_species)[mask],
                   s=50, alpha=0.6, c=[colors_yk[cluster_id]], 
                   label=f'Group {cluster_id+1} (n={np.sum(mask)})',
                   edgecolors='black', linewidth=0.5)
    
    ax.set_xlabel('Average Duration (minutes)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Average Species Count', fontsize=12, fontweight='bold')
    ax.set_title(f'Yu-Kelling Clusters (K={K_yk})\n{location_name}', 
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('TrueSkill vs Yu-Kelling Clustering Comparison', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_cluster_alignment(
    comparison_df: pd.DataFrame,
    location_name: str,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Visual comparison of TrueSkill clusters vs Yu-Kelling groups.

    Left: heatmap of cross-tab (fraction of observers in each Yu-K group
          belonging to each TrueSkill cluster).
    Right: boxplot of TrueSkill conservative scores by Yu-K group.

    Parameters
    ----------
    comparison_df : pd.DataFrame
        Output of build_trueskill_yu_alignment().
    location_name : str
        Name of the location (for titles).
    save_path : str or Path, optional
        If given, save the figure here.

    Returns
    -------
    fig : plt.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Left: cross-tab heatmap ---
    ctab = pd.crosstab(
        comparison_df["yk_cluster"],
        comparison_df["ts_cluster"],
    )
    # Normalize by Yu-K group to get fractions
    ctab_pct = ctab.div(ctab.sum(axis=1), axis=0)

    sns.heatmap(
        ctab_pct,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        ax=axes[0],
        cbar_kws={"label": "Fraction of Yu-K observers"},
    )
    axes[0].set_xlabel("TrueSkill cluster")
    axes[0].set_ylabel("Yu-Kelling group")
    axes[0].set_title(f"Cluster overlap\n{location_name}")

    # Pretty tick labels: G1, G2... for Yu-K; C1, C2... for TS
    axes[0].set_yticklabels(
        [f"G{g+1}" for g in ctab_pct.index],
        rotation=0,
    )
    axes[0].set_xticklabels(
        [f"C{c+1}" for c in ctab_pct.columns],
        rotation=0,
    )

    # --- Right: TrueSkill distribution per Yu-K group ---
    sns.boxplot(
        data=comparison_df,
        x="yk_cluster",
        y="conservative",
        ax=axes[1],
    )
    axes[1].set_xlabel("Yu-Kelling group")
    axes[1].set_ylabel("TrueSkill conservative score (μ − 3σ)")
    axes[1].set_title(f"TrueSkill skill within Yu-K groups\n{location_name}")
    axes[1].set_xticklabels(
        [f"G{g+1}" for g in sorted(comparison_df["yk_cluster"].unique())]
    )
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.suptitle("TrueSkill vs Yu-Kelling – Cluster Alignment", fontsize=14, fontweight="bold")
    plt.tight_layout()

    plt.show()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_trueskill_criterion(
    info_dict: Dict[str, Any],
    loc_name: str,
    save_path: Optional[str] = None
) -> Figure:
    """
    Plot the model selection criterion for Gaussian Mixture Model clustering
    used to choose the number of TrueSkill clusters.

    Parameters
    ----------
    info_dict : dict
        Dictionary containing model selection information with the keys:
        - "K_values": sequence of candidate numbers of clusters (K).
        - "crit_values": sequence of criterion values corresponding to each K.
          These can be Calinski–Harabasz scores, negative BIC, or a custom
          criterion.
        - "best_K": the selected optimal number of clusters.
        - "selection" (optional): string indicating the selection criterion.
          Supported values:
            * "ch"  : Calinski–Harabasz score  (higher is better).
            * "bic" : negative BIC             (higher is better).
          Any other value will be treated as a generic criterion.
    loc_name : str
        Name of the location/region for which the model selection is performed.
        Used in the plot title.
    save_path : str, optional
        If provided, path where the figure will be saved as a PNG file
        (e.g. "outputs/trueskill_gmm_selection_bg.png").

    Returns
    -------
    matplotlib.figure.Figure
        The matplotlib Figure object containing the plot. This can be further
        modified or displayed by the caller.

    Notes
    -----
    The function plots the criterion values against K, marks the selected
    best_K with a vertical dashed line, and optionally saves the figure.
    """
    K_values = info_dict["K_values"]
    crit_values = info_dict["crit_values"]
    best_K = info_dict["best_K"]
    sel = info_dict.get("selection", "criterion")

    # Label depending on selection method
    if sel == "ch":
        y_label = "Calinski–Harabasz score (higher is better)"
        title = f"GMM model selection (CH) – {loc_name}"
    elif sel == "bic":
        y_label = "−BIC (higher is better)"
        title = f"GMM model selection (−BIC) – {loc_name}"
    else:
        y_label = "Selection criterion"
        title = f"GMM model selection – {loc_name}"

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(K_values, crit_values, marker="o")
    ax.axvline(best_K, color="red", linestyle="--", label=f"Best K = {best_K}")
    ax.set_xlabel("K")
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig