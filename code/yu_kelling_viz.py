"""
Visualization Module for Yu + Kelling Observer Skill Model

Creates comprehensive plots to analyze and present clustering results similar to
those in Yu et al. (2014).

Author: eBird Observer Skill Analysis Project
Date: November 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Dict, Optional
import warnings

warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def plot_sac_by_cluster(
    observer_data: List[Tuple[np.ndarray, np.ndarray]],
    cluster_assignments: np.ndarray,
    params,
    duration_range: Tuple[float, float] = (0, 120),
    n_points: int = 100,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot Species Accumulation Curves for each cluster.
    
    Args:
        observer_data: List of (X, Y) tuples for all observers
        cluster_assignments: Cluster assignment for each observer
        params: Fitted model parameters
        duration_range: Min and max duration for plotting
        n_points: Number of points for smooth curves
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    K = len(params.pi)
    fig, ax = plt.subplots(figsize=(12, 8))
    
    duration_vals = np.linspace(duration_range[0], duration_range[1], n_points)
    sqrt_duration = np.sqrt(duration_vals)
    
    cluster_slopes = params.beta[:, 1]
    sorted_clusters = np.argsort(cluster_slopes)[::-1]
    colors = plt.cm.Set1(np.linspace(0, 1, K))
    
    for rank, k in enumerate(sorted_clusters):
        predictions = params.beta[k, 0] + params.beta[k, 1] * sqrt_duration
        std_error = np.sqrt(params.sigma_sq)
        ci_lower = predictions - 1.96 * std_error
        ci_upper = predictions + 1.96 * std_error
        
        n_observers = np.sum(cluster_assignments == k)
        pct_observers = 100 * n_observers / len(cluster_assignments)
        
        label = f"Group {rank+1} ({pct_observers:.1f}%)"
        ax.plot(duration_vals, predictions, color=colors[rank], 
                linewidth=2.5, label=label, alpha=0.9)
        ax.fill_between(duration_vals, ci_lower, ci_upper, 
                        color=colors[rank], alpha=0.2)
    
    ax.set_xlabel('Duration (minutes)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Species on Checklist', fontsize=12, fontweight='bold')
    ax.set_title('Species Accumulation Curves by Observer Skill Group', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_cluster_characteristics(
    observer_data: List[Tuple[np.ndarray, np.ndarray]],
    cluster_assignments: np.ndarray,
    params,
    save_path: Optional[str] = None
) -> plt.Figure:
    """Plot characteristics of each cluster."""
    K = len(params.pi)
    cluster_slopes = params.beta[:, 1]
    sorted_clusters = np.argsort(cluster_slopes)[::-1]
    
    stats = []
    for k in sorted_clusters:
        cluster_observers = np.where(cluster_assignments == k)[0]
        n_observers = len(cluster_observers)
        
        checklists_per_obs = [len(observer_data[i][0]) for i in cluster_observers]
        avg_species = [np.mean(observer_data[i][1]) for i in cluster_observers]
        
        stats.append({
            'cluster': k,
            'n_observers': n_observers,
            'pct_observers': 100 * n_observers / len(observer_data),
            'avg_checklists': np.mean(checklists_per_obs),
            'avg_species': np.mean(avg_species),
            'intercept': params.beta[k, 0],
            'slope': params.beta[k, 1]
        })
    
    df_stats = pd.DataFrame(stats)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    colors = plt.cm.Set1(np.linspace(0, 1, K))
    x_pos = np.arange(K)
    
    # Number of observers
    axes[0].bar(x_pos, df_stats['n_observers'], color=colors)
    axes[0].set_xlabel('Cluster Group')
    axes[0].set_ylabel('Number of Observers')
    axes[0].set_title('Observers per Cluster', fontweight='bold')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([f'G{i+1}' for i in range(K)])
    
    # Percentage
    axes[1].bar(x_pos, df_stats['pct_observers'], color=colors)
    axes[1].set_xlabel('Cluster Group')
    axes[1].set_ylabel('Percentage (%)')
    axes[1].set_title('Percentage of Observers', fontweight='bold')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([f'G{i+1}' for i in range(K)])
    
    # Avg checklists
    axes[2].bar(x_pos, df_stats['avg_checklists'], color=colors)
    axes[2].set_xlabel('Cluster Group')
    axes[2].set_ylabel('Avg Checklists')
    axes[2].set_title('Avg Checklists per Observer', fontweight='bold')
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels([f'G{i+1}' for i in range(K)])
    
    # Avg species
    axes[3].bar(x_pos, df_stats['avg_species'], color=colors)
    axes[3].set_xlabel('Cluster Group')
    axes[3].set_ylabel('Avg Species Count')
    axes[3].set_title('Avg Species per Checklist', fontweight='bold')
    axes[3].set_xticks(x_pos)
    axes[3].set_xticklabels([f'G{i+1}' for i in range(K)])
    
    # Slope
    axes[4].bar(x_pos, df_stats['slope'], color=colors)
    axes[4].set_xlabel('Cluster Group')
    axes[4].set_ylabel('Slope (β₁)')
    axes[4].set_title('SAC Slope Coefficient', fontweight='bold')
    axes[4].set_xticks(x_pos)
    axes[4].set_xticklabels([f'G{i+1}' for i in range(K)])
    
    # Intercept
    axes[5].bar(x_pos, df_stats['intercept'], color=colors)
    axes[5].set_xlabel('Cluster Group')
    axes[5].set_ylabel('Intercept (β₀)')
    axes[5].set_title('SAC Intercept Coefficient', fontweight='bold')
    axes[5].set_xticks(x_pos)
    axes[5].set_xticklabels([f'G{i+1}' for i in range(K)])
    
    plt.suptitle('Cluster Characteristics Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_model_selection(
    results: Dict[int, any],
    metric: str = 'val_avg_log_likelihood',
    save_path: Optional[str] = None
) -> plt.Figure:
    """Plot model selection results."""
    K_values = sorted(results.keys())
    
    if metric == 'val_avg_log_likelihood':
        values = [results[K].val_avg_log_likelihood for K in K_values]
        ylabel = 'Average Log-Likelihood (Validation)'
    else:
        values = [results[K].avg_log_likelihood for K in K_values]
        ylabel = 'Average Log-Likelihood (Training)'
    
    best_K = K_values[np.argmax(values)]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(K_values, values, marker='o', markersize=10, linewidth=2.5, color='steelblue')
    ax.axvline(best_K, color='red', linestyle='--', linewidth=2, alpha=0.7, 
               label=f'Best K = {best_K}')
    
    ax.set_xlabel('Number of Clusters (K)', fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax.set_title('Model Selection', fontsize=14, fontweight='bold')
    ax.set_xticks(K_values)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)
    
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig



# ====
# Location Comparison Visualizations
# ====

def plot_location_comparison_sac(
    results_dict: Dict[str, Dict],
    duration_range: Tuple[float, float] = (0, 120),
    n_points: int = 100,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Compare Species Accumulation Curves across multiple locations.
    
    Creates side-by-side subplot comparisons showing SAC for each location.
    
    Args:
        results_dict: Dictionary mapping location names to model results
        duration_range: Min and max duration for plotting
        n_points: Number of points for smooth curves
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    n_locations = len(results_dict)
    fig, axes = plt.subplots(1, n_locations, figsize=(6*n_locations, 6))
    
    if n_locations == 1:
        axes = [axes]
    
    duration_vals = np.linspace(duration_range[0], duration_range[1], n_points)
    sqrt_duration = np.sqrt(duration_vals)
    
    for idx, (loc_name, results) in enumerate(results_dict.items()):
        ax = axes[idx]
        
        params = results['best_result'].params
        cluster_assignments = results['best_result'].cluster_assignments
        K = len(params.pi)
        
        cluster_slopes = params.beta[:, 1]
        sorted_clusters = np.argsort(cluster_slopes)[::-1]
        colors = plt.cm.Set1(np.linspace(0, 1, K))
        
        for rank, k in enumerate(sorted_clusters):
            predictions = params.beta[k, 0] + params.beta[k, 1] * sqrt_duration
            std_error = np.sqrt(params.sigma_sq)
            ci_lower = predictions - 1.96 * std_error
            ci_upper = predictions + 1.96 * std_error
            
            n_observers = np.sum(cluster_assignments == k)
            pct_observers = 100 * n_observers / len(cluster_assignments)
            
            label = f"Group {rank+1} ({pct_observers:.1f}%)"
            ax.plot(duration_vals, predictions, color=colors[rank], 
                    linewidth=2.5, label=label, alpha=0.9)
            ax.fill_between(duration_vals, ci_lower, ci_upper, 
                            color=colors[rank], alpha=0.2)
        
        ax.set_xlabel('Duration (minutes)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Species Count', fontsize=11, fontweight='bold')
        ax.set_title(f'{loc_name}\n(K={K} clusters)', fontsize=12, fontweight='bold')
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Species Accumulation Curves: Location Comparison', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_location_comparison_clusters(
    results_dict: Dict[str, Dict],
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Compare cluster characteristics across locations.
    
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
    width = 0.2
    
    # Collect statistics
    all_stats = {}
    max_K = 0
    
    for loc_name, results in results_dict.items():
        params = results['best_result'].params
        cluster_assignments = results['best_result'].cluster_assignments
        observer_data = results['observer_data']
        K = len(params.pi)
        max_K = max(max_K, K)
        
        cluster_slopes = params.beta[:, 1]
        sorted_clusters = np.argsort(cluster_slopes)[::-1]
        
        stats = []
        for k in sorted_clusters:
            cluster_observers = np.where(cluster_assignments == k)[0]
            n_observers = len(cluster_observers)
            
            if n_observers > 0:
                avg_species = np.mean([np.mean(observer_data[i][1]) for i in cluster_observers])
            else:
                avg_species = 0
            
            stats.append({
                'n_observers': n_observers,
                'pct_observers': 100 * n_observers / len(observer_data),
                'avg_species': avg_species,
                'slope': params.beta[k, 1]
            })
        
        all_stats[loc_name] = stats
    
    # Plot 1: Number of observers per cluster
    ax = axes[0]
    for cluster_idx in range(max_K):
        offsets = np.arange(max_K) * width - (max_K - 1) * width / 2
        values = []
        for loc_name in location_names:
            stats = all_stats[loc_name]
            if cluster_idx < len(stats):
                values.append(stats[cluster_idx]['n_observers'])
            else:
                values.append(0)
        ax.bar(x + offsets[cluster_idx], values, width, 
               label=f'Group {cluster_idx+1}', alpha=0.8)
    
    ax.set_xlabel('Location', fontsize=11, fontweight='bold')
    ax.set_ylabel('Number of Observers', fontsize=11, fontweight='bold')
    ax.set_title('Observers per Cluster by Location', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(location_names, rotation=15, ha='right')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Percentage of observers
    ax = axes[1]
    for cluster_idx in range(max_K):
        offsets = np.arange(max_K) * width - (max_K - 1) * width / 2
        values = []
        for loc_name in location_names:
            stats = all_stats[loc_name]
            if cluster_idx < len(stats):
                values.append(stats[cluster_idx]['pct_observers'])
            else:
                values.append(0)
        ax.bar(x + offsets[cluster_idx], values, width, 
               label=f'Group {cluster_idx+1}', alpha=0.8)
    
    ax.set_xlabel('Location', fontsize=11, fontweight='bold')
    ax.set_ylabel('Percentage (%)', fontsize=11, fontweight='bold')
    ax.set_title('Observer Distribution by Location', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(location_names, rotation=15, ha='right')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Average species per cluster
    ax = axes[2]
    for cluster_idx in range(max_K):
        offsets = np.arange(max_K) * width - (max_K - 1) * width / 2
        values = []
        for loc_name in location_names:
            stats = all_stats[loc_name]
            if cluster_idx < len(stats):
                values.append(stats[cluster_idx]['avg_species'])
            else:
                values.append(0)
        ax.bar(x + offsets[cluster_idx], values, width, 
               label=f'Group {cluster_idx+1}', alpha=0.8)
    
    ax.set_xlabel('Location', fontsize=11, fontweight='bold')
    ax.set_ylabel('Avg Species per Checklist', fontsize=11, fontweight='bold')
    ax.set_title('Species Detection by Location', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(location_names, rotation=15, ha='right')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: SAC slopes
    ax = axes[3]
    for cluster_idx in range(max_K):
        offsets = np.arange(max_K) * width - (max_K - 1) * width / 2
        values = []
        for loc_name in location_names:
            stats = all_stats[loc_name]
            if cluster_idx < len(stats):
                values.append(stats[cluster_idx]['slope'])
            else:
                values.append(0)
        ax.bar(x + offsets[cluster_idx], values, width, 
               label=f'Group {cluster_idx+1}', alpha=0.8)
    
    ax.set_xlabel('Location', fontsize=11, fontweight='bold')
    ax.set_ylabel('SAC Slope (β₁)', fontsize=11, fontweight='bold')
    ax.set_title('Skill Level by Location', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(location_names, rotation=15, ha='right')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Cluster Characteristics: Location Comparison', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_model_selection_comparison(
    results_dict: Dict[str, Dict],
    metric: str = 'val_avg_log_likelihood',
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Compare model selection across locations.
    
    Args:
        results_dict: Dictionary mapping location names to model results
        metric: Metric to plot ('val_avg_log_likelihood' or 'avg_log_likelihood')
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for loc_name, results in results_dict.items():
        model_results = results['model_results']
        K_values = sorted(model_results.keys())
        
        if metric == 'val_avg_log_likelihood':
            values = [model_results[K].val_avg_log_likelihood for K in K_values]
            ylabel = 'Average Log-Likelihood (Validation)'
        else:
            values = [model_results[K].avg_log_likelihood for K in K_values]
            ylabel = 'Average Log-Likelihood (Training)'
        
        best_K = results['best_K']
        
        ax.plot(K_values, values, marker='o', markersize=8, linewidth=2.5, 
                label=f'{loc_name} (best K={best_K})', alpha=0.8)
    
    ax.set_xlabel('Number of Clusters (K)', fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax.set_title('Model Selection Comparison Across Locations', fontsize=14, fontweight='bold')
    ax.set_xticks(K_values)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    plt.tight_layout()

    plt.show()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig