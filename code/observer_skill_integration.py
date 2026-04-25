"""
Observer Skill Model Integration Module

Provides high-level functions to run both Yu and Kelling models and compare results.
Handles data preprocessing, environmental covariate extraction, and model execution.

Author: eBird Observer Skill Analysis Project
Date: November 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
import warnings

# Import models
from yu_kelling_model import MixtureSACModel, train_model_selection
from kelling_model import KellingGAMMModel, KellingModelResults, run_kelling_model
from environmental_covariates import MCD12Q1CovariateExtractor, SimplifiedCovariateExtractor


def run_both_models(
    df: pd.DataFrame,
    mcd12q1_dir: Optional[str] = None,
    species_col: str = 'species_count',
    duration_col: str = 'duration_minutes',
    observer_col: str = 'observer_id',
    K_values: List[int] = [2, 3, 4, 5],
    use_real_landcover: bool = True,
    random_state: int = 42,
    verbose: bool = True
) -> Dict:
    """
    Run both Yu and Kelling models and compare results.
    
    Args:
        df: DataFrame with checklist data
        mcd12q1_dir: Directory containing MCD12Q1 TIF files
        species_col: Column name for species count
        duration_col: Column name for duration in minutes
        observer_col: Column name for observer ID
        K_values: List of K values for Yu model
        use_real_landcover: Whether to use real landcover data
        random_state: Random seed
        verbose: Whether to print progress
    
    Returns:
        Dictionary containing:
            - 'yu_results': Yu model results
            - 'kelling_results': Kelling model results
            - 'comparison': DataFrame comparing observer scores from both models
    """
    if verbose:
        print("="*80)
        print("RUNNING BOTH YU AND KELLING OBSERVER SKILL MODELS")
        print("="*80)
        print(f"\nDataset: {len(df):,} checklists")
        print(f"Unique observers: {df[observer_col].nunique():,}")
        print(f"Species range: {df[species_col].min()}-{df[species_col].max()}")
        print(f"Duration range: {df[duration_col].min():.1f}-{df[duration_col].max():.1f} minutes")
    
    # ========================================
    # 1. Run Yu Model (Mixture of SACs)
    # ========================================
    if verbose:
        print("\n" + "="*80)
        print("PART 1: RUNNING YU MODEL (Mixture of Species Accumulation Curves)")
        print("="*80)
    
    yu_results = run_yu_model(
        df=df,
        species_col=species_col,
        duration_col=duration_col,
        observer_col=observer_col,
        K_values=K_values,
        random_state=random_state,
        verbose=verbose
    )
    
    # ========================================
    # 2. Run Kelling Model (GAMM with covariates)
    # ========================================
    if verbose:
        print("\n" + "="*80)
        print("PART 2: RUNNING KELLING MODEL (GAMM with Environmental Covariates)")
        print("="*80)
    
    kelling_results = run_kelling_model(
        df=df,
        mcd12q1_dir=mcd12q1_dir,
        species_col=species_col,
        duration_col=duration_col,
        observer_col=observer_col,
        use_real_landcover=use_real_landcover,
        verbose=verbose
    )
    
    # ========================================
    # 3. Compare Results
    # ========================================
    if verbose:
        print("\n" + "="*80)
        print("PART 3: COMPARING RESULTS")
        print("="*80)
    
    comparison_df = compare_model_results(
        yu_results=yu_results,
        kelling_results=kelling_results,
        verbose=verbose
    )
    
    # Create output dictionary
    output = {
        'yu_results': yu_results,
        'kelling_results': kelling_results,
        'comparison': comparison_df
    }
    
    if verbose:
        print("\n" + "="*80)
        print("ANALYSIS COMPLETE!")
        print("="*80)
        print("\nAccess results:")
        print("  - output['yu_results']: Yu model clustering results")
        print("  - output['kelling_results']: Kelling model SAC indices")
        print("  - output['comparison']: Side-by-side comparison of observer scores")
    
    return output


def run_yu_model(
    df: pd.DataFrame,
    species_col: str = 'species_count',
    duration_col: str = 'duration_minutes',
    observer_col: str = 'observer_id',
    K_values: List[int] = [2, 3, 4, 5],
    val_fraction: float = 0.2,
    n_restarts: int = 5,
    random_state: int = 42,
    verbose: bool = True
) -> Dict:
    """
    Run Yu mixture of SAC model.
    
    Args:
        df: DataFrame with checklist data
        species_col: Column for species count
        duration_col: Column for duration
        observer_col: Column for observer ID
        K_values: List of K values to try
        val_fraction: Fraction for validation
        n_restarts: Number of random restarts
        random_state: Random seed
        verbose: Print progress
    
    Returns:
        Dictionary with model results
    """
    # Prepare observer data
    observer_data_list = []
    observer_ids = []
    
    for observer_id, group in df.groupby(observer_col):
        X = group[duration_col].values
        Y = group[species_col].values
        
        if len(X) >= 5:  # Minimum number of checklists
            observer_data_list.append((X, Y))
            observer_ids.append(observer_id)
    
    if verbose:
        print(f"\nPrepared data for {len(observer_data_list)} observers")
        print(f"(Filtered out observers with < 5 checklists)")
    
    # Split train/validation
    n_train = int(len(observer_data_list) * (1 - val_fraction))
    np.random.seed(random_state)
    indices = np.random.permutation(len(observer_data_list))
    
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]
    
    train_data = [observer_data_list[i] for i in train_indices]
    val_data = [observer_data_list[i] for i in val_indices]
    train_ids = [observer_ids[i] for i in train_indices]
    val_ids = [observer_ids[i] for i in val_indices]
    
    if verbose:
        print(f"Train set: {len(train_data)} observers")
        print(f"Validation set: {len(val_data)} observers")
    
    # Run model selection
    model_results = train_model_selection(
        observer_data_train=train_data,
        observer_data_val=val_data,
        K_values=K_values,
        n_restarts=n_restarts,
        use_cuda=False,
        random_state=random_state
    )
    
    # Select best K
    best_K = max(model_results.keys(), 
                  key=lambda k: model_results[k].val_avg_log_likelihood)
    best_result = model_results[best_K]
    
    if verbose:
        print(f"\nBest model: K={best_K} clusters")
        print(f"Validation avg log-likelihood: {best_result.val_avg_log_likelihood:.4f}")
        
        # Print cluster sizes
        unique, counts = np.unique(best_result.cluster_assignments, return_counts=True)
        print(f"\nCluster sizes:")
        for cluster_id, count in zip(unique, counts):
            pct = 100 * count / len(counts)
            print(f"  Cluster {cluster_id}: {count} observers ({pct:.1f}%)")
    
    # Create observer score dataframe
    observer_scores = pd.DataFrame({
        'observer_id': observer_ids,
        'cluster': best_result.cluster_assignments,
        'cluster_probability': np.max(best_result.responsibilities, axis=1)
    })
    
    return {
        'model_results': model_results,
        'best_K': best_K,
        'best_result': best_result,
        'observer_scores': observer_scores,
        'observer_ids': observer_ids,
        'train_ids': train_ids,
        'val_ids': val_ids
    }


def compare_model_results(
    yu_results: Dict,
    kelling_results: KellingModelResults,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Compare observer scores from Yu and Kelling models.
    
    Args:
        yu_results: Results from Yu model
        kelling_results: Results from Kelling model
        verbose: Print comparison statistics
    
    Returns:
        DataFrame comparing observer scores
    """
    # Get Yu scores (cluster assignments)
    yu_scores = yu_results['observer_scores'].copy()
    
    # Get Kelling scores
    kelling_scores = kelling_results.observer_scores.copy()
    
    # Merge on observer_id
    comparison = pd.merge(
        yu_scores,
        kelling_scores,
        on='observer_id',
        how='outer',
        suffixes=('_yu', '_kelling')
    )
    
    # Add rankings
    comparison['yu_rank'] = comparison['cluster'].rank(ascending=False, method='min')
    comparison['kelling_rank'] = comparison['sac_index'].rank(ascending=False, method='min')
    comparison['rank_difference'] = abs(comparison['yu_rank'] - comparison['kelling_rank'])
    
    if verbose:
        print("\nComparison Statistics:")
        print(f"  Observers in both models: {comparison['observer_id'].notna().sum()}")
        print(f"  Observers only in Yu: {comparison['cluster'].notna().sum() - comparison['sac_index'].notna().sum()}")
        print(f"  Observers only in Kelling: {comparison['sac_index'].notna().sum() - comparison['cluster'].notna().sum()}")
        
        # Correlation between rankings (for observers in both)
        both_mask = comparison['cluster'].notna() & comparison['sac_index'].notna()
        if both_mask.sum() > 0:
            correlation = comparison.loc[both_mask, ['yu_rank', 'kelling_rank']].corr().iloc[0, 1]
            print(f"\n  Rank correlation (Pearson): {correlation:.3f}")
            
            # Spearman correlation
            from scipy.stats import spearmanr
            spearman_corr, _ = spearmanr(
                comparison.loc[both_mask, 'yu_rank'],
                comparison.loc[both_mask, 'kelling_rank']
            )
            print(f"  Rank correlation (Spearman): {spearman_corr:.3f}")
        
        print("\nTop 10 observers by Kelling SAC index:")
        top_kelling = comparison.nlargest(10, 'sac_index')[
            ['observer_id', 'cluster', 'sac_index', 'kelling_rank']
        ]
        print(top_kelling.to_string(index=False))
    
    return comparison.sort_values('sac_index', ascending=False)


def export_kelling_scores(
    kelling_results: KellingModelResults,
    output_path: str,
    include_metadata: bool = True
):
    """
    Export Kelling model SAC indices (observer scores) to file.
    
    Args:
        kelling_results: Results from Kelling model
        output_path: Path to output file
        include_metadata: Whether to include model metadata as comments
    """
    # Get observer scores
    scores = kelling_results.observer_scores.copy()
    
    # Add rank
    scores['rank'] = range(1, len(scores) + 1)
    
    # Reorder columns
    scores = scores[['rank', 'observer_id', 'sac_index']]
    
    # Export to CSV
    scores.to_csv(output_path, index=False)
    
    # Add metadata as comments if requested
    if include_metadata:
        with open(output_path, 'r') as f:
            content = f.read()
        
        metadata = f"""# Kelling Model Observer Scores (SAC Indices)
# Generated: {pd.Timestamp.now()}
# 
# Model Info:
#   - Total observers: {len(scores)}
#   - Log-likelihood: {kelling_results.log_likelihood:.2f}
#   - AIC: {kelling_results.aic:.2f}
#   - BIC: {kelling_results.bic:.2f}
#   - Converged: {kelling_results.converged}
#   - Iterations: {kelling_results.n_iterations}
#
# SAC Index = expected species count for standardized 1-hour survey
# Higher values indicate higher observer skill
#
"""
        with open(output_path, 'w') as f:
            f.write(metadata)
            f.write(content)
    
    print(f"Kelling scores exported to {output_path}")


def summarize_results(
    yu_results: Dict,
    kelling_results: KellingModelResults,
    output_dir: Optional[str] = None
) -> str:
    """
    Generate a text summary of model results.
    
    Args:
        yu_results: Results from Yu model
        kelling_results: Results from Kelling model
        output_dir: Optional directory to save summary file
    
    Returns:
        Summary text
    """
    summary_lines = []
    summary_lines.append("="*80)
    summary_lines.append("OBSERVER SKILL ANALYSIS SUMMARY")
    summary_lines.append("="*80)
    summary_lines.append("")
    
    # Yu Model Summary
    summary_lines.append("YU MODEL (Mixture of Species Accumulation Curves)")
    summary_lines.append("-"*80)
    summary_lines.append(f"Best K: {yu_results['best_K']} clusters")
    summary_lines.append(f"Total observers: {len(yu_results['observer_ids'])}")
    summary_lines.append(f"Converged: {yu_results['best_result'].converged}")
    summary_lines.append(f"Log-likelihood: {yu_results['best_result'].log_likelihood:.2f}")
    summary_lines.append("")
    
    summary_lines.append("Cluster Distribution:")
    unique, counts = np.unique(yu_results['best_result'].cluster_assignments, return_counts=True)
    for cluster_id, count in zip(unique, counts):
        pct = 100 * count / len(counts)
        summary_lines.append(f"  Cluster {cluster_id}: {count:4d} observers ({pct:5.1f}%)")
    summary_lines.append("")
    
    # Kelling Model Summary
    summary_lines.append("KELLING MODEL (GAMM with Environmental Covariates)")
    summary_lines.append("-"*80)
    summary_lines.append(f"Total observers: {len(kelling_results.sac_indices)}")
    summary_lines.append(f"Converged: {kelling_results.converged}")
    summary_lines.append(f"Iterations: {kelling_results.n_iterations}")
    summary_lines.append(f"Log-likelihood: {kelling_results.log_likelihood:.2f}")
    summary_lines.append(f"AIC: {kelling_results.aic:.2f}")
    summary_lines.append(f"BIC: {kelling_results.bic:.2f}")
    summary_lines.append("")
    
    summary_lines.append("SAC Index Statistics:")
    sac_values = list(kelling_results.sac_indices.values())
    summary_lines.append(f"  Mean: {np.mean(sac_values):.2f}")
    summary_lines.append(f"  Median: {np.median(sac_values):.2f}")
    summary_lines.append(f"  Std Dev: {np.std(sac_values):.2f}")
    summary_lines.append(f"  Min: {np.min(sac_values):.2f}")
    summary_lines.append(f"  Max: {np.max(sac_values):.2f}")
    summary_lines.append("")
    
    summary_lines.append("Top 10 Observers by Kelling SAC Index:")
    summary_lines.append("-"*80)
    for i, row in kelling_results.observer_scores.head(10).iterrows():
        summary_lines.append(f"  {i+1:2d}. {row['observer_id']:20s}  SAC Index: {row['sac_index']:6.2f}")
    summary_lines.append("")
    
    summary_lines.append("="*80)
    
    summary_text = "\n".join(summary_lines)
    
    # Save to file if output_dir provided
    if output_dir is not None:
        output_path = Path(output_dir) / "model_results_summary.txt"
        with open(output_path, 'w') as f:
            f.write(summary_text)
        print(f"Summary saved to {output_path}")
    
    return summary_text


# Example usage function
def example_usage():
    """
    Example of how to use the integration module.
    """
    print("""
    Example Usage:
    --------------
    
    # 1. Load eBird data
    df = pd.read_csv('ebird_data.csv')
    
    # 2. Run both models
    from observer_skill_integration import run_both_models
    
    results = run_both_models(
        df=df,
        mcd12q1_dir='inputs/MCD12Q1_2024',
        species_col='species_count',
        duration_col='duration_minutes',
        observer_col='observer_id',
        K_values=[2, 3, 4, 5],
        use_real_landcover=True,
        verbose=True
    )
    
    # 3. Access results
    yu_results = results['yu_results']
    kelling_results = results['kelling_results']
    comparison = results['comparison']
    
    # 4. Export Kelling scores
    from observer_skill_integration import export_kelling_scores
    
    export_kelling_scores(
        kelling_results,
        output_path='kelling_observer_scores.csv'
    )
    
    # 5. Generate summary
    from observer_skill_integration import summarize_results
    
    summary = summarize_results(
        yu_results,
        kelling_results,
        output_dir='output'
    )
    print(summary)
    """)


if __name__ == "__main__":
    example_usage()
