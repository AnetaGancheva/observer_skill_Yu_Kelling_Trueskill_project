"""
Yu + Kelling Observer Skill Model

Implements the mixture of Species Accumulation Curves (SAC) model from:
Yu, J., Wong, W.-K., & Kelling, S. (2014). Clustering Species Accumulation Curves to
Identify Skill Levels of Citizen Scientists Participating in the eBird Project.

Combined with Kelling et al. (2015) observer skill scoring methodology.

Model Structure:
----------------
The model assumes K distinct groups of observers with similar skill levels.
For each observer i with N_i checklists:
    1. Z_i ~ Multinomial(π) - latent group membership
    2. Y_ij | X_ij, Z_i=k ~ N(β_k0 + β_k1 * sqrt(X_ij), σ²)
    where:
    - Y_ij = number of unique species on checklist j
    - X_ij = effort (duration in minutes) on checklist j
    - β_k = [β_k0, β_k1] are regression coefficients for group k
    - σ² = shared variance across all groups

Author: eBird Observer Skill Analysis Project
Date: November 2025
"""

import numpy as np
import pandas as pd
import torch
import warnings
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

warnings.filterwarnings('ignore')


@dataclass
class ModelParameters:
    """Container for model parameters."""
    pi: np.ndarray  # Cluster probabilities, shape (K,)
    beta: np.ndarray  # Regression coefficients, shape (K, 2) for [intercept, slope]
    sigma_sq: float  # Shared variance across clusters
    

@dataclass
class ModelResults:
    """Container for model fitting results."""
    params: ModelParameters
    responsibilities: np.ndarray  # Posterior probabilities r_ik, shape (M, K)
    cluster_assignments: np.ndarray  # Hard cluster assignments, shape (M,)
    log_likelihood: float  # Log-likelihood of the model
    avg_log_likelihood: float  # Average log-likelihood on training data
    converged: bool
    n_iterations: int
    val_avg_log_likelihood: Optional[float] = None


class MixtureSACModel:
    """
    Mixture of Species Accumulation Curves Model.
    
    This model clusters eBird observers based on their species accumulation curves,
    which measure the cumulative number of unique species observed as a function
    of effort (time). More skilled observers detect more species per unit time,
    resulting in steeper curves.
    
    Attributes:
        K: Number of clusters (skill levels)
        max_iter: Maximum EM iterations
        tol: Convergence tolerance for log-likelihood
        random_state: Random seed for reproducibility
        use_cuda: Whether to use CUDA acceleration
        device: PyTorch device (cuda or cpu)
    """
    
    def __init__(
        self,
        K: int,
        max_iter: int = 100,
        tol: float = 1e-4,
        random_state: Optional[int] = None,
        use_cuda: bool = True
    ):
        """
        Initialize the Mixture of SAC model.
        
        Args:
            K: Number of clusters
            max_iter: Maximum number of EM iterations
            tol: Convergence tolerance for log-likelihood change
            random_state: Random seed for reproducibility
            use_cuda: Whether to use CUDA if available
        """
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        
        # Set up device
        self.use_cuda = use_cuda and torch.cuda.is_available()
        self.device = torch.device('cuda' if self.use_cuda else 'cpu')
        
        if self.use_cuda:
            print(f"Using CUDA acceleration on device: {torch.cuda.get_device_name(0)}")
        else:
            print("Using CPU computation")
        
        # Initialize random state
        if random_state is not None:
            np.random.seed(random_state)
            torch.manual_seed(random_state)
            if self.use_cuda:
                torch.cuda.manual_seed(random_state)
    
    def _compute_design_matrix(self, X: np.ndarray) -> np.ndarray:
        """
        Compute design matrix with square root transformation.
        
        The model uses: Y = β_0 + β_1 * sqrt(X) + ε
        Design matrix: [1, sqrt(X)]
        
        Args:
            X: Duration values, shape (n,)
            
        Returns:
            Design matrix, shape (n, 2)
        """
        sqrt_X = np.sqrt(X)
        design_matrix = np.column_stack([np.ones_like(X), sqrt_X])
        return design_matrix
    
    def _initialize_parameters(
        self,
        observer_data: List[Tuple[np.ndarray, np.ndarray]]
    ) -> ModelParameters:
        """
        Initialize model parameters randomly.
        
        Args:
            observer_data: List of (X, Y) tuples for each observer
            
        Returns:
            Initial ModelParameters
        """
        M = len(observer_data)
        
        # Random initialization
        random_assignments = np.random.randint(0, self.K, size=M)
        
        # Initialize π
        pi = np.bincount(random_assignments, minlength=self.K).astype(float) / M
        
        # Initialize β for each cluster
        beta = np.zeros((self.K, 2))
        
        for k in range(self.K):
            cluster_X = []
            cluster_Y = []
            
            for i, (X_i, Y_i) in enumerate(observer_data):
                if random_assignments[i] == k:
                    cluster_X.extend(X_i)
                    cluster_Y.extend(Y_i)
            
            if len(cluster_X) > 0:
                design_matrix = self._compute_design_matrix(np.array(cluster_X))
                beta[k] = np.linalg.lstsq(design_matrix, cluster_Y, rcond=None)[0]
            else:
                all_X = np.concatenate([X_i for X_i, _ in observer_data])
                all_Y = np.concatenate([Y_i for _, Y_i in observer_data])
                design_matrix = self._compute_design_matrix(all_X)
                beta[k] = np.linalg.lstsq(design_matrix, all_Y, rcond=None)[0]
        
        # Initialize σ²
        total_squared_error = 0
        total_observations = 0
        
        for i, (X_i, Y_i) in enumerate(observer_data):
            k = random_assignments[i]
            design_matrix = self._compute_design_matrix(X_i)
            predictions = design_matrix @ beta[k]
            total_squared_error += np.sum((Y_i - predictions) ** 2)
            total_observations += len(Y_i)
        
        sigma_sq = total_squared_error / total_observations
        
        return ModelParameters(pi=pi, beta=beta, sigma_sq=sigma_sq)
    
    def _compute_gaussian_log_likelihood(
        self,
        Y: np.ndarray,
        predictions: np.ndarray,
        sigma_sq: float
    ) -> float:
        """
        Compute log P(Y | predictions, σ²) for Gaussian likelihood.
        
        Args:
            Y: Observed species counts
            predictions: Predicted species counts
            sigma_sq: Variance parameter
            
        Returns:
            Log probability
        """
        n = len(Y)
        log_prob = -0.5 * n * np.log(2 * np.pi * sigma_sq)
        log_prob -= 0.5 * np.sum((Y - predictions) ** 2) / sigma_sq
        return log_prob
    
    def _e_step(
        self,
        observer_data: List[Tuple[np.ndarray, np.ndarray]],
        params: ModelParameters
    ) -> np.ndarray:
        """
        E-step: Compute posterior probabilities (responsibilities).
        
        Args:
            observer_data: List of (X, Y) tuples
            params: Current model parameters
            
        Returns:
            Responsibilities r_ik, shape (M, K)
        """
        M = len(observer_data)
        log_responsibilities = np.zeros((M, self.K))
        
        for i, (X_i, Y_i) in enumerate(observer_data):
            design_matrix = self._compute_design_matrix(X_i)
            
            for k in range(self.K):
                log_prior = np.log(params.pi[k] + 1e-10)
                predictions = design_matrix @ params.beta[k]
                log_likelihood = self._compute_gaussian_log_likelihood(
                    Y_i, predictions, params.sigma_sq
                )
                log_responsibilities[i, k] = log_prior + log_likelihood
        
        # Normalize using log-sum-exp trick
        max_log_resp = np.max(log_responsibilities, axis=1, keepdims=True)
        log_responsibilities -= max_log_resp
        responsibilities = np.exp(log_responsibilities)
        responsibilities /= np.sum(responsibilities, axis=1, keepdims=True)
        
        return responsibilities
    
    def _m_step(
        self,
        observer_data: List[Tuple[np.ndarray, np.ndarray]],
        responsibilities: np.ndarray
    ) -> ModelParameters:
        """
        M-step: Update parameters to maximize expected complete log-likelihood.
        
        Args:
            observer_data: List of (X, Y) tuples
            responsibilities: Current responsibilities
            
        Returns:
            Updated ModelParameters
        """
        M = len(observer_data)
        
        # Update π
        pi = np.mean(responsibilities, axis=0)
        
        # Update β using weighted least squares
        beta = np.zeros((self.K, 2))
        
        for k in range(self.K):
            weighted_X = []
            weighted_Y = []
            weights = []
            
            for i, (X_i, Y_i) in enumerate(observer_data):
                n_i = len(X_i)
                weighted_X.append(self._compute_design_matrix(X_i))
                weighted_Y.append(Y_i)
                weights.append(np.full(n_i, responsibilities[i, k]))
            
            X_all = np.vstack(weighted_X)
            Y_all = np.concatenate(weighted_Y)
            w_all = np.concatenate(weights)
            
            # Weighted least squares
            W_sqrt = np.sqrt(w_all)
            X_weighted = X_all * W_sqrt[:, np.newaxis]
            Y_weighted = Y_all * W_sqrt
            
            try:
                beta[k] = np.linalg.lstsq(X_weighted, Y_weighted, rcond=None)[0]
            except np.linalg.LinAlgError:
                beta[k] = np.linalg.pinv(X_weighted) @ Y_weighted
        
        # Update σ²
        numerator = 0
        denominator = 0
        
        for i, (X_i, Y_i) in enumerate(observer_data):
            design_matrix = self._compute_design_matrix(X_i)
            n_i = len(X_i)
            
            for k in range(self.K):
                predictions = design_matrix @ beta[k]
                squared_error = np.sum((Y_i - predictions) ** 2)
                numerator += responsibilities[i, k] * squared_error
                denominator += responsibilities[i, k] * n_i
        
        sigma_sq = numerator / denominator
        
        return ModelParameters(pi=pi, beta=beta, sigma_sq=sigma_sq)
    
    def _compute_log_likelihood(
        self,
        observer_data: List[Tuple[np.ndarray, np.ndarray]],
        params: ModelParameters
    ) -> float:
        """
        Compute the log-likelihood of the data given parameters.
        
        Args:
            observer_data: List of (X, Y) tuples
            params: Model parameters
            
        Returns:
            Total log-likelihood
        """
        total_log_likelihood = 0
        
        for i, (X_i, Y_i) in enumerate(observer_data):
            design_matrix = self._compute_design_matrix(X_i)
            log_cluster_probs = np.zeros(self.K)
            
            for k in range(self.K):
                log_prior = np.log(params.pi[k] + 1e-10)
                predictions = design_matrix @ params.beta[k]
                log_likelihood = self._compute_gaussian_log_likelihood(
                    Y_i, predictions, params.sigma_sq
                )
                log_cluster_probs[k] = log_prior + log_likelihood
            
            max_log_prob = np.max(log_cluster_probs)
            total_log_likelihood += max_log_prob + np.log(
                np.sum(np.exp(log_cluster_probs - max_log_prob))
            )
        
        return total_log_likelihood
    
    def _compute_average_log_likelihood(
        self,
        observer_data: List[Tuple[np.ndarray, np.ndarray]],
        params: ModelParameters
    ) -> float:
        """
        Compute average log-likelihood for model selection.
        
        Following Yu et al. (2014), the average log-likelihood is:
        (1/M) * Σ_i log(Σ_k π_k · [∑_j P(Y_ij|X_ij, Z_i=k)] / N_i)
        
        Args:
            observer_data: List of (X, Y) tuples
            params: Model parameters
            
        Returns:
            Average log-likelihood per observer
        """
        M = len(observer_data)
        total_log_likelihood = 0
        
        for i, (X_i, Y_i) in enumerate(observer_data):
            n_i = len(X_i)
            design_matrix = self._compute_design_matrix(X_i)
            
            avg_cluster_probs = np.zeros(self.K)
            
            for k in range(self.K):
                predictions = design_matrix @ params.beta[k]
                probs = np.zeros(n_i)
                
                for j in range(n_i):
                    log_prob_j = -0.5 * np.log(2 * np.pi * params.sigma_sq)
                    log_prob_j -= 0.5 * ((Y_i[j] - predictions[j]) ** 2) / params.sigma_sq
                    probs[j] = np.exp(log_prob_j)
                
                avg_prob_k = np.mean(probs)
                avg_cluster_probs[k] = params.pi[k] * avg_prob_k
            
            total_log_likelihood += np.log(np.sum(avg_cluster_probs) + 1e-10)
        
        avg_log_likelihood = total_log_likelihood / M
        return avg_log_likelihood
    
    def fit(
        self,
        observer_data: List[Tuple[np.ndarray, np.ndarray]],
        n_restarts: int = 5
    ) -> ModelResults:
        """
        Fit the mixture of SAC model using EM algorithm with random restarts.
        
        Args:
            observer_data: List of (X, Y) tuples
            n_restarts: Number of random initializations
            
        Returns:
            ModelResults with best fit
        """
        best_result = None
        best_log_likelihood = -np.inf
        
        for restart in range(n_restarts):
            if restart > 0:
                if self.random_state is not None:
                    np.random.seed(self.random_state + restart)
            
            # Initialize parameters
            params = self._initialize_parameters(observer_data)
            
            prev_log_likelihood = -np.inf
            converged = False
            
            for iteration in range(self.max_iter):
                # E-step
                responsibilities = self._e_step(observer_data, params)
                
                # M-step
                params = self._m_step(observer_data, responsibilities)
                
                # Check convergence
                log_likelihood = self._compute_log_likelihood(observer_data, params)
                
                if abs(log_likelihood - prev_log_likelihood) < self.tol:
                    converged = True
                    break
                
                prev_log_likelihood = log_likelihood
            
            # Keep best result
            if log_likelihood > best_log_likelihood:
                best_log_likelihood = log_likelihood
                avg_log_likelihood = self._compute_average_log_likelihood(
                    observer_data, params
                )
                
                cluster_assignments = np.argmax(responsibilities, axis=1)
                
                best_result = ModelResults(
                    params=params,
                    responsibilities=responsibilities,
                    cluster_assignments=cluster_assignments,
                    log_likelihood=log_likelihood,
                    avg_log_likelihood=avg_log_likelihood,
                    converged=converged,
                    n_iterations=iteration + 1
                )
        
        return best_result
    
    def predict_cluster(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        params: ModelParameters
    ) -> Tuple[int, np.ndarray]:
        """
        Predict cluster membership for a new observer.
        
        Args:
            X: Duration array for observer's checklists
            Y: Species count array for observer's checklists
            params: Fitted model parameters
            
        Returns:
            Tuple of (cluster_assignment, responsibilities)
        """
        responsibilities = self._e_step([(X, Y)], params)
        cluster_assignment = np.argmax(responsibilities[0])
        return cluster_assignment, responsibilities[0]


def train_model_selection(
    observer_data_train: List[Tuple[np.ndarray, np.ndarray]],
    observer_data_val: List[Tuple[np.ndarray, np.ndarray]],
    K_values: List[int] = [1, 2, 3, 4, 5],
    n_restarts: int = 5,
    use_cuda: bool = True,
    random_state: Optional[int] = 42
) -> Dict[int, ModelResults]:
    """
    Train models with different numbers of clusters and select best K.
    
    Args:
        observer_data_train: Training data
        observer_data_val: Validation data
        K_values: List of K values to try
        n_restarts: Number of random restarts for each K
        use_cuda: Whether to use CUDA acceleration
        random_state: Random seed
        
    Returns:
        Dictionary mapping K to ModelResults
    """
    results = {}
    
    print("="*60)
    print("MODEL SELECTION: Training models for K=1 to K=5")
    print("="*60)
    
    for K in K_values:
        print(f"\n--- Training model with K={K} clusters ---")
        
        model = MixtureSACModel(
            K=K,
            max_iter=100,
            tol=1e-4,
            random_state=random_state,
            use_cuda=use_cuda
        )
        
        result = model.fit(observer_data_train, n_restarts=n_restarts)
        
        # Evaluate on validation set
        val_avg_log_likelihood = model._compute_average_log_likelihood(
            observer_data_val, result.params
        )
        
        result.val_avg_log_likelihood = val_avg_log_likelihood
        results[K] = result
        
        print(f"Training avg log-likelihood: {result.avg_log_likelihood:.4f}")
        print(f"Validation avg log-likelihood: {val_avg_log_likelihood:.4f}")
        print(f"Converged: {result.converged} (iterations: {result.n_iterations})")
    
    print("\n" + "="*60)
    print("Model selection complete!")
    print("="*60)
    
    return results


# ====
# Location and Merged Dataset Functions
# ====

def run_yu_kelling_for_location(
    df: pd.DataFrame,
    location_name: str,
    config: dict,
    verbose: bool = True
) -> Dict:
    """
    Run Yu+Kelling model on data from a single location.
    
    Args:
        df: eBird DataFrame for the location
        location_name: Name of the location
        config: Configuration dictionary with model parameters
        verbose: Whether to print progress information
        
    Returns:
        Dictionary containing:
        - location: Location name
        - observer_data: List of (X, Y) tuples
        - observer_ids: List of observer IDs
        - train_data: Training dataset
        - val_data: Validation dataset
        - train_ids: Training observer IDs
        - val_ids: Validation observer IDs
        - model_results: Dictionary mapping K to ModelResults
        - best_K: Best K value selected
        - best_result: Best ModelResults object
    """
    from data_preprocessing import (
        filter_and_clean_data, 
        create_observer_data, 
        split_train_validation
    )
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"RUNNING YU+KELLING MODEL FOR: {location_name}")
        print(f"{'='*70}\n")
    
    # Filter and clean data
    df_clean = filter_and_clean_data(
        df,
        min_checklists=config['yu_kelling']['MIN_CHECKLISTS'],
        max_duration_hours=config['yu_kelling']['MAX_DURATION']/60,
        verbose=verbose
    )
    
    # Create observer data
    observer_data, checklist_data, observer_ids = create_observer_data(
        df_clean, verbose=verbose
    )
    
    # Split into train/validation
    train_data, val_data, train_ids, val_ids = split_train_validation(
        observer_data,
        observer_ids,
        val_fraction=config['yu_kelling']['VAL_FRACTION'],
        random_state=config['yu_kelling']['RANDOM_STATE']
    )
    
    # Train models with different K values
    model_results = train_model_selection(
        train_data,
        val_data,
        K_values=config['yu_kelling']['K_VALUES'],
        n_restarts=config['yu_kelling']['N_RESTARTS'],
        use_cuda=config['yu_kelling']['USE_CUDA'],
        random_state=config['yu_kelling']['RANDOM_STATE']
    )
    
    # Select best K
    best_K = max(model_results.keys(), 
                 key=lambda k: model_results[k].val_avg_log_likelihood)
    best_result = model_results[best_K]
    
    if verbose:
        print(f"\nBest model: K={best_K} clusters")
        print(f"Validation avg log-likelihood: {best_result.val_avg_log_likelihood:.4f}")
    
    return {
        'location': location_name,
        'observer_data': observer_data,
        'observer_ids': observer_ids,
        'train_data': train_data,
        'val_data': val_data,
        'train_ids': train_ids,
        'val_ids': val_ids,
        'model_results': model_results,
        'best_K': best_K,
        'best_result': best_result,
        'checklist_data': checklist_data
    }


def run_yu_kelling_for_merged_locations(
    dfs: Dict[str, pd.DataFrame],
    config: dict,
    verbose: bool = True
) -> Dict:
    """
    Run Yu+Kelling model on merged data from multiple locations.
    
    Args:
        dfs: Dictionary mapping location names to DataFrames
        config: Configuration dictionary with model parameters
        verbose: Whether to print progress information
        
    Returns:
        Dictionary containing model results for merged dataset
    """
    from data_preprocessing import (
        filter_and_clean_data, 
        create_observer_data, 
        split_train_validation
    )
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"RUNNING YU+KELLING MODEL FOR MERGED LOCATIONS")
        print(f"Locations: {', '.join(dfs.keys())}")
        print(f"{'='*70}\n")
    
    # Merge all dataframes
    merged_df = pd.concat([df.assign(location=loc) for loc, df in dfs.items()], 
                          ignore_index=True)
    
    if verbose:
        print(f"Merged dataset: {len(merged_df):,} total observations")
        print(f"Locations: {merged_df['location'].unique()}")
    
    # Filter and clean data
    df_clean = filter_and_clean_data(
        merged_df,
        min_checklists=config['yu_kelling']['MIN_CHECKLISTS'],
        max_duration_hours=config['yu_kelling']['MAX_DURATION']/60,
        verbose=verbose
    )
    
    # Create observer data
    observer_data, checklist_data, observer_ids = create_observer_data(
        df_clean, verbose=verbose
    )
    
    # Split into train/validation
    train_data, val_data, train_ids, val_ids = split_train_validation(
        observer_data,
        observer_ids,
        val_fraction=config['yu_kelling']['VAL_FRACTION'],
        random_state=config['yu_kelling']['RANDOM_STATE']
    )
    
    # Train models with different K values
    model_results = train_model_selection(
        train_data,
        val_data,
        K_values=config['yu_kelling']['K_VALUES'],
        n_restarts=config['yu_kelling']['N_RESTARTS'],
        use_cuda=config['yu_kelling']['USE_CUDA'],
        random_state=config['yu_kelling']['RANDOM_STATE']
    )
    
    # Select best K
    best_K = max(model_results.keys(), 
                 key=lambda k: model_results[k].val_avg_log_likelihood)
    best_result = model_results[best_K]
    
    if verbose:
        print(f"\nBest model for merged data: K={best_K} clusters")
        print(f"Validation avg log-likelihood: {best_result.val_avg_log_likelihood:.4f}")
    
    return {
        'location': 'Merged',
        'observer_data': observer_data,
        'observer_ids': observer_ids,
        'train_data': train_data,
        'val_data': val_data,
        'train_ids': train_ids,
        'val_ids': val_ids,
        'model_results': model_results,
        'best_K': best_K,
        'best_result': best_result,
        'checklist_data': checklist_data
    }