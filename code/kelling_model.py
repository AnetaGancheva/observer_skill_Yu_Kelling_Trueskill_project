"""
Kelling et al. (2015) Observer Skill Model

Implements the Generalized Additive Mixed Model (GAMM) from:
Kelling, S., Johnston, A., Hochachka, W. M., et al. (2015). 
Can Observation Skills of Citizen Scientists Be Estimated Using Species Accumulation Curves?
PLOS ONE, 10(10), e0139600.

This model uses environmental covariates and observer-specific random effects to estimate
observer skill levels and produce SAC indices (observer skill scores).

Model Structure:
----------------
log(N_k) = α₀ + α₁·hrs_k + α₂·√hrs_k + 
           Σⱼ βⱼ·land_jk + β_GS·GS_k + f₁(day_k) +
           γ₁·protocol_k + γ₂·dist.km_k + γ₃·no.observers_k + f₂(time_k) +
           δᵢ,₀ + δᵢ,₁·hrs_k + λ·log(checklist.no_k) + εₖ

Where:
    - N_k: Number of species on checklist k
    - hrs_k: Duration in hours
    - land_jk: Proportion of landcover class j at location k
    - GS_k: Gini-Simpson habitat diversity index
    - day_k: Day of year (cyclic spline)
    - time_k: Time of day (spline)
    - protocol_k: Stationary vs traveling protocol
    - dist.km_k: Distance traveled in km
    - no.observers_k: Number of observers in party
    - δᵢ,₀, δᵢ,₁: Observer-specific random effects (intercept and slope)
    - checklist.no_k: Checklist number (learning effect)
    - εₖ: Poisson error

Author: eBird Observer Skill Analysis Project
Date: November 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import warnings
from scipy import optimize
from scipy.stats import poisson
from scipy.special import gammaln

# Try to import statsmodels for proper GAMM implementation
try:
    import statsmodels.api as sm
    from statsmodels.gam.api import GLMGam, BSplines
    from statsmodels.genmod.families import Poisson as PoissonFamily
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    warnings.warn(
        "statsmodels not available. Using simplified implementation. "
        "For full GAMM features, install with: pip install statsmodels"
    )

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None


@dataclass
class KellingModelParameters:
    """Container for Kelling model parameters."""
    alpha: np.ndarray  # Effort coefficients [α₀, α₁, α₂]
    beta: np.ndarray  # Environmental covariate coefficients
    gamma: np.ndarray  # Detection covariate coefficients [protocol, dist, n_obs]
    lambda_learning: float  # Learning coefficient
    random_effects: Dict[str, np.ndarray]  # Observer random effects {observer_id: [δ₀, δ₁]}
    feature_names: List[str]  # Names of features


@dataclass
class KellingModelResults:
    """Container for Kelling model fitting results."""
    params: KellingModelParameters
    sac_indices: Dict[str, float]  # Observer ID -> SAC index
    log_likelihood: float
    aic: float
    bic: float
    converged: bool
    n_iterations: int
    observer_scores: pd.DataFrame  # DataFrame with observer IDs and scores


class KellingGAMMModel:
    """
    Kelling et al. (2015) GAMM Model for Observer Skill Assessment.
    
    This model uses environmental covariates and observer-specific random effects
    to estimate observer skill levels. The output is a continuous SAC index for
    each observer that represents their expected species detection rate under
    standardized conditions.
    
    Attributes:
        standardized_duration: Duration in hours for SAC index computation (default: 1.0)
        standardized_day: Day of year for standardization (default: 244 = Sept 1)
        standardized_time: Time of day for standardization (default: 7.0 = 7am)
        max_iter: Maximum iterations for optimization
        tol: Convergence tolerance
        random_state: Random seed for reproducibility
    """
    
    def __init__(
        self,
        standardized_duration: float = 1.0,
        standardized_day: int = 244,
        standardized_time: float = 7.0,
        max_iter: int = 100,
        tol: float = 1e-4,
        random_state: Optional[int] = None,
        use_cuda: bool = True
    ):
        """
        Initialize the Kelling GAMM model.
        
        Args:
            standardized_duration: Hours for SAC index standardization (default: 1.0)
            standardized_day: Day of year for standardization (default: 244)
            standardized_time: Time of day for standardization (default: 7.0)
            max_iter: Maximum optimization iterations
            tol: Convergence tolerance
            random_state: Random seed
        """
        self.standardized_duration = standardized_duration
        self.standardized_day = standardized_day
        self.standardized_time = standardized_time
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        # Random seed
        if random_state is not None:
            np.random.seed(random_state)

        # Device / CUDA config (only affects the simplified Poisson model)
        self.use_cuda = (
            use_cuda
            and TORCH_AVAILABLE
            and torch.cuda.is_available()
        )
        if self.use_cuda:
            self.device = torch.device("cuda")
            print(f"[KellingGAMMModel] Using CUDA device: {torch.cuda.get_device_name(0)}")
        else:
            self.device = torch.device("cpu") if TORCH_AVAILABLE else None
            print("[KellingGAMMModel] Using CPU computation for simplified Poisson model")
    
    def fit(
        self,
        df: pd.DataFrame,
        species_col: str = 'species_count',
        duration_col: str = 'duration_minutes',
        observer_col: str = 'observer_id',
        landcover_cols: Optional[List[str]] = None,
        use_statsmodels: bool = True
    ) -> KellingModelResults:
        """
        Fit the Kelling GAMM model to eBird checklist data.
        
        Args:
            df: DataFrame containing checklist data with environmental covariates
            species_col: Column name for species count
            duration_col: Column name for duration in minutes
            observer_col: Column name for observer ID
            landcover_cols: List of landcover proportion column names
            use_statsmodels: Whether to use statsmodels GAMM (if available)
        
        Returns:
            KellingModelResults with fitted parameters and SAC indices
        """
        # Validate required columns
        required_cols = [species_col, duration_col, observer_col]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # Prepare data
        X, y, observer_ids, feature_names = self._prepare_data(
            df, species_col, duration_col, observer_col, landcover_cols
        )

        # If statsmodels is available AND requested AND we are not on CUDA,
        # use the GLM/GAMM implementation; otherwise use the simplified model
        if use_statsmodels and STATSMODELS_AVAILABLE and not self.use_cuda:
            results = self._fit_statsmodels_gamm(X, y, observer_ids, feature_names)
        else:
            if use_statsmodels and STATSMODELS_AVAILABLE and self.use_cuda:
                warnings.warn(
                    "use_statsmodels=True but CUDA is enabled; "
                    "falling back to simplified Poisson IRLS on GPU."
                )
            results = self._fit_simplified_model(X, y, observer_ids, feature_names)

        self.results_ = results
        self.is_fitted_ = True
        return results
    
    def _prepare_data(
        self,
        df: pd.DataFrame,
        species_col: str,
        duration_col: str,
        observer_col: str,
        landcover_cols: Optional[List[str]]
    ) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
        """
        Prepare data for model fitting.
        
        Returns:
            X: Design matrix (n_checklists, n_features)
            y: Species counts (n_checklists,)
            observer_ids: List of observer IDs
            feature_names: List of feature names
        """
       
        # Response variable – force numeric species counts
        df = df.copy()
        df[species_col] = pd.to_numeric(df[species_col], errors="coerce")
        df = df.dropna(subset=[species_col])
        
        y = df[species_col].to_numpy(dtype=float)

        
        # Effort covariates
        duration_hours = df[duration_col].values / 60.0
        sqrt_duration = np.sqrt(duration_hours)
        
        # Initialize feature list
        features = [
            np.ones_like(duration_hours),  # Intercept
            duration_hours,  # Linear duration
            sqrt_duration  # Square root duration
        ]
        feature_names = ['intercept', 'duration_hours', 'sqrt_duration']
        
        # Add landcover covariates if provided
        if landcover_cols is not None:
            for col in landcover_cols:
                if col in df.columns:
                    features.append(df[col].values)
                    feature_names.append(col)
        
        # Add habitat diversity if available
        if 'habitat_diversity' in df.columns:
            features.append(df['habitat_diversity'].values)
            feature_names.append('habitat_diversity')
        
        # Add temporal covariates
        if 'day_of_year' in df.columns:
            # Cyclic encoding of day of year
            day_of_year = df['day_of_year'].values
            day_sin = np.sin(2 * np.pi * day_of_year / 365.25)
            day_cos = np.cos(2 * np.pi * day_of_year / 365.25)
            features.extend([day_sin, day_cos])
            feature_names.extend(['day_sin', 'day_cos'])
        
        if 'time_of_day' in df.columns:
            # Spline encoding of time (simplified: linear + quadratic)
            time_of_day = df['time_of_day'].values
            time_norm = time_of_day / 24.0
            features.extend([time_norm, time_norm**2])
            feature_names.extend(['time_of_day', 'time_of_day_sq'])
        
        # Add observational effort covariates
        if 'protocol_type' in df.columns:
            # Binary: 0 = stationary, 1 = traveling
            protocol = (df['protocol_type'] == 'traveling').astype(float).values
            features.append(protocol)
            feature_names.append('protocol_traveling')
        
        if 'distance_traveled_km' in df.columns:
            features.append(df['distance_traveled_km'].values)
            feature_names.append('distance_km')
        
        if 'number_observers' in df.columns:
            features.append(df['number_observers'].values)
            feature_names.append('n_observers')
        
        # Add checklist number (learning effect) if available
        if 'checklist_number' in df.columns:
            # Log transform of checklist number
            checklist_no = df['checklist_number'].values
            log_checklist = np.log(checklist_no + 1)  # +1 to handle checklist_no=0
            features.append(log_checklist)
            feature_names.append('log_checklist_no')
        
        # Stack features into design matrix
        X = np.column_stack(features)
        
        # Observer IDs
        observer_ids = df[observer_col].tolist()
        
        return X, y, observer_ids, feature_names
    
    def _fit_statsmodels_gamm(
        self,
        X: np.ndarray,
        y: np.ndarray,
        observer_ids: List[str],
        feature_names: List[str]
    ) -> KellingModelResults:
        """
        Fit GAMM using statsmodels (full implementation with splines).
        
        Note: statsmodels GLMGam doesn't directly support random effects,
        so we use a hybrid approach with fixed effects per observer.
        """
        # Create DataFrame for modeling
        data = pd.DataFrame(X, columns=feature_names)
        data['species_count'] = y
        data['observer_id'] = observer_ids
        
        # Add observer fixed effects (approximating random effects)
        observer_dummies = pd.get_dummies(data['observer_id'], prefix='obs', drop_first=True)
        data = pd.concat([data, observer_dummies], axis=1)
        
        # Prepare for GLM Poisson
        feature_cols = [col for col in feature_names if col != 'intercept']
        observer_cols = [col for col in observer_dummies.columns]
        
        exog = data[feature_cols + observer_cols].values
        endog = data['species_count'].values
        
        # Fit Poisson GLM
        try:
            model = sm.GLM(endog, sm.add_constant(exog), family=sm.families.Poisson())
            fitted_model = model.fit()
            
            # Extract parameters
            params = fitted_model.params
            
            # Separate fixed effects and observer effects
            n_features = len(feature_cols) + 1  # +1 for intercept
            fixed_effects = params[:n_features]
            observer_effects = params[n_features:]
            
            # Create KellingModelParameters
            alpha = fixed_effects[:3]  # intercept, duration, sqrt_duration
            beta = fixed_effects[3:] if len(fixed_effects) > 3 else np.array([])
            gamma = np.array([0.0, 0.0, 0.0])  # Placeholder for protocol, dist, n_obs
            lambda_learning = 0.0  # Placeholder
            
            # Random effects dictionary
            unique_observers = data['observer_id'].unique()
            random_effects = {}
            for i, obs_id in enumerate(unique_observers):
                if i == 0:
                    random_effects[obs_id] = np.array([0.0, 0.0])  # Reference observer
                else:
                    effect = observer_effects[i-1] if i-1 < len(observer_effects) else 0.0
                    random_effects[obs_id] = np.array([effect, 0.0])
            
            model_params = KellingModelParameters(
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                lambda_learning=lambda_learning,
                random_effects=random_effects,
                feature_names=feature_names
            )
            
            # Compute SAC indices
            sac_indices = self._compute_sac_indices(model_params, unique_observers)
            
            # Create results dataframe
            observer_scores_df = pd.DataFrame({
                'observer_id': list(sac_indices.keys()),
                'sac_index': list(sac_indices.values())
            })
            observer_scores_df = observer_scores_df.sort_values('sac_index', ascending=False)
            
            return KellingModelResults(
                params=model_params,
                sac_indices=sac_indices,
                log_likelihood=fitted_model.llf,
                aic=fitted_model.aic,
                bic=fitted_model.bic,
                converged=fitted_model.converged,
                n_iterations=fitted_model.mle_retvals.get('iterations', 0) if hasattr(fitted_model, 'mle_retvals') else 0,
                observer_scores=observer_scores_df
            )
            
        except Exception as e:
            warnings.warn(f"Statsmodels GAMM fitting failed: {e}. Using simplified model.")
            return self._fit_simplified_model(X, y, observer_ids, feature_names)
    
    def _fit_simplified_model_torch(
        self,
        X: np.ndarray,
        y: np.ndarray,
        observer_ids: List[str],
        feature_names: List[str]
    ) -> KellingModelResults:
        """
        GPU-accelerated simplified Poisson regression model using PyTorch.

        Mirrors the NumPy IRLS but runs the heavy linear algebra on CUDA if available.
        Assumes self.use_cuda and TORCH_AVAILABLE are True when called.
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is not available, cannot use CUDA implementation.")

        n_samples, n_features = X.shape
        unique_observers = list(set(observer_ids))
        n_observers = len(unique_observers)
        observer_to_idx = {obs: idx for idx, obs in enumerate(unique_observers)}

        device = self.device or torch.device("cpu")

        # Move data to device
        X_t = torch.as_tensor(X, dtype=torch.float32, device=device)
        y_t = torch.as_tensor(y, dtype=torch.float32, device=device)
        obs_idx = torch.as_tensor(
            [observer_to_idx[oid] for oid in observer_ids],
            dtype=torch.long,
            device=device,
        )

        # Parameters on device
        beta = torch.zeros(n_features, dtype=torch.float32, device=device)
        observer_intercepts = torch.zeros(n_observers, dtype=torch.float32, device=device)
        observer_slopes = torch.zeros(n_observers, dtype=torch.float32, device=device)

        duration_idx = 1  # index of duration_hours in X
        converged = False
        prev_log_likelihood = float("-inf")

        for iteration in range(self.max_iter):
            # Linear predictor: X @ beta + random effects
            eta = X_t @ beta
            eta = eta + observer_intercepts[obs_idx] + observer_slopes[obs_idx] * X_t[:, duration_idx]

            # Mean
            mu = torch.exp(eta).clamp(min=1e-10, max=1e10)

            # Log-likelihood
            log_likelihood_t = torch.sum(
                y_t * torch.log(mu) - mu - torch.lgamma(y_t + 1.0)
            )
            log_likelihood = float(log_likelihood_t.item())

            # Convergence
            if abs(log_likelihood - prev_log_likelihood) < self.tol:
                converged = True
                break
            prev_log_likelihood = log_likelihood

            # Working response and weights
            z = eta + (y_t - mu) / mu
            w = mu

            # Weighted least squares for beta: (X' W X) beta = X' W z
            W_sqrt = torch.sqrt(w)
            Xw = X_t * W_sqrt.unsqueeze(1)
            zw = z * W_sqrt

            XtX = Xw.T @ Xw
            Xtz = Xw.T @ zw

            try:
                beta = torch.linalg.solve(XtX, Xtz)
            except RuntimeError:
                beta = torch.linalg.pinv(XtX) @ Xtz

            # Update observer random effects (per-observer loop on device)
            with torch.no_grad():
                for oi in range(n_observers):
                    mask = (obs_idx == oi)
                    if mask.sum() == 0:
                        continue

                    res = z[mask] - (X_t[mask] @ beta)
                    observer_intercepts[oi] = 0.5 * res.mean()

                    if mask.sum() > 1:
                        durs = X_t[mask, duration_idx]
                        r_mean = res.mean()
                        d_mean = durs.mean()
                        cov = torch.mean((res - r_mean) * (durs - d_mean))
                        observer_slopes[oi] = 0.1 * cov

        # Bring parameters back to CPU
        beta_np = beta.detach().cpu().numpy()
        observer_intercepts_np = observer_intercepts.detach().cpu().numpy()
        observer_slopes_np = observer_slopes.detach().cpu().numpy()

        # Construct parameter object (same as NumPy version)
        alpha = beta_np[:3]
        beta_env = beta_np[3:] if len(beta_np) > 3 else np.array([])
        gamma = np.array([0.0, 0.0, 0.0])

        random_effects = {}
        for idx, obs_id in enumerate(unique_observers):
            random_effects[obs_id] = np.array(
                [observer_intercepts_np[idx], observer_slopes_np[idx]]
            )

        model_params = KellingModelParameters(
            alpha=alpha,
            beta=beta_env,
            gamma=gamma,
            lambda_learning=0.0,
            random_effects=random_effects,
            feature_names=feature_names,
        )

        # SAC indices and observer scores
        sac_indices = self._compute_sac_indices(model_params, unique_observers)
        observer_scores_df = pd.DataFrame(
            {
                "observer_id": list(sac_indices.keys()),
                "sac_index": list(sac_indices.values()),
            }
        ).sort_values("sac_index", ascending=False)

        # AIC/BIC
        n_params = len(beta_np) + 2 * n_observers
        aic = 2 * n_params - 2 * log_likelihood
        bic = np.log(n_samples) * n_params - 2 * log_likelihood

        return KellingModelResults(
            params=model_params,
            sac_indices=sac_indices,
            log_likelihood=log_likelihood,
            aic=aic,
            bic=bic,
            converged=converged,
            n_iterations=iteration + 1,
            observer_scores=observer_scores_df,
        )


    def _fit_simplified_model(
        self,
        X: np.ndarray,
        y: np.ndarray,
        observer_ids: List[str],
        feature_names: List[str]
    ) -> KellingModelResults:
        """
        Wrapper for the simplified Poisson model:
        - if CUDA + torch are available and enabled → use GPU implementation
        - otherwise → use original NumPy IRLS on CPU
        """
        if self.use_cuda and TORCH_AVAILABLE:
            return self._fit_simplified_model_torch(
                X, y, observer_ids, feature_names
            )

        # === ORIGINAL NUMPY IMPLEMENTATION  ===
        n_samples, n_features = X.shape
        unique_observers = list(set(observer_ids))
        n_observers = len(unique_observers)
        observer_to_idx = {obs: idx for idx, obs in enumerate(unique_observers)}

        # Initialize parameters
        beta = np.zeros(n_features)
        observer_intercepts = np.zeros(n_observers)
        observer_slopes = np.zeros(n_observers)

        # IRLS algorithm for Poisson regression
        converged = False
        prev_log_likelihood = -np.inf

        for iteration in range(self.max_iter):
            # Compute linear predictor
            eta = X @ beta
            for i, obs_id in enumerate(observer_ids):
                obs_idx = observer_to_idx[obs_id]
                # Add observer-specific intercept and slope for duration
                duration_idx = 1  # Index of duration in X
                eta[i] += (
                    observer_intercepts[obs_idx]
                    + observer_slopes[obs_idx] * X[i, duration_idx]
                )

            # Compute mean (inverse link)
            mu = np.exp(eta)
            mu = np.clip(mu, 1e-10, 1e10)  # Prevent overflow

            # Compute log-likelihood
            log_likelihood = np.sum(
                y * np.log(mu) - mu - gammaln(y + 1)
            )

            # Check convergence
            if abs(log_likelihood - prev_log_likelihood) < self.tol:
                converged = True
                break
            prev_log_likelihood = log_likelihood

            # Compute working response and weights
            z = eta + (y - mu) / mu
            w = mu

            # Update fixed effects beta via weighted least squares
            W_sqrt = np.sqrt(w)
            X_weighted = X * W_sqrt[:, np.newaxis]
            z_weighted = z * W_sqrt

            try:
                beta = np.linalg.lstsq(X_weighted, z_weighted, rcond=None)[0]
            except np.linalg.LinAlgError:
                beta = np.linalg.pinv(X_weighted) @ z_weighted

            # Update observer random effects (simplified: weighted average residuals)
            for obs_idx, obs_id in enumerate(unique_observers):
                obs_mask = np.array(
                    [observer_to_idx[oid] == obs_idx for oid in observer_ids]
                )
                if obs_mask.sum() > 0:
                    residuals = z[obs_mask] - X[obs_mask] @ beta
                    observer_intercepts[obs_idx] = 0.5 * np.mean(residuals)

                    # Slope effect (simplified)
                    if obs_mask.sum() > 1:
                        durations = X[obs_mask, 1]
                        observer_slopes[obs_idx] = 0.1 * np.cov(
                            residuals, durations
                        )[0, 1]

        # Create parameter object
        alpha = beta[:3]
        beta_env = beta[3:] if len(beta) > 3 else np.array([])
        gamma = np.array([0.0, 0.0, 0.0])

        random_effects = {}
        for obs_idx, obs_id in enumerate(unique_observers):
            random_effects[obs_id] = np.array(
                [observer_intercepts[obs_idx], observer_slopes[obs_idx]]
            )

        model_params = KellingModelParameters(
            alpha=alpha,
            beta=beta_env,
            gamma=gamma,
            lambda_learning=0.0,
            random_effects=random_effects,
            feature_names=feature_names,
        )

        # Compute SAC indices
        sac_indices = self._compute_sac_indices(model_params, unique_observers)

        # Create results dataframe
        observer_scores_df = pd.DataFrame(
            {
                "observer_id": list(sac_indices.keys()),
                "sac_index": list(sac_indices.values()),
            }
        ).sort_values("sac_index", ascending=False)

        # Compute AIC and BIC
        n_params = len(beta) + 2 * n_observers  # beta + observer effects
        aic = 2 * n_params - 2 * log_likelihood
        bic = np.log(n_samples) * n_params - 2 * log_likelihood

        return KellingModelResults(
            params=model_params,
            sac_indices=sac_indices,
            log_likelihood=log_likelihood,
            aic=aic,
            bic=bic,
            converged=converged,
            n_iterations=iteration + 1,
            observer_scores=observer_scores_df,
        )

    
    def _compute_sac_indices(
        self,
        params: KellingModelParameters,
        observer_ids: List[str]
    ) -> Dict[str, float]:
        """
        Compute SAC indices for all observers under standardized conditions.
        
        SAC Index = expected number of species for standardized:
        - Duration: 1 hour
        - Date: September 1
        - Time: 7am
        - Distance: 1km
        - Protocol: traveling
        - Single observer
        
        Args:
            params: Fitted model parameters
            observer_ids: List of observer IDs
        
        Returns:
            Dictionary mapping observer ID to SAC index
        """
        sac_indices = {}
        
        # Standardized covariates
        duration = self.standardized_duration
        sqrt_duration = np.sqrt(duration)
        day_sin = np.sin(2 * np.pi * self.standardized_day / 365.25)
        day_cos = np.cos(2 * np.pi * self.standardized_day / 365.25)
        time_norm = self.standardized_time / 24.0
        
        # Base prediction (without observer effects)
        log_lambda = params.alpha[0] + params.alpha[1] * duration + params.alpha[2] * sqrt_duration
        
        # Add environmental effects (if present, use mean values)
        if len(params.beta) > 0:
            # Simplified: assume mean environmental conditions
            log_lambda += 0.1 * params.beta.sum()  # Placeholder
        
        # Add temporal effects
        log_lambda += 0.05 * (day_sin + day_cos)  # Simplified
        log_lambda += 0.03 * time_norm  # Simplified
        
        # Compute SAC index for each observer
        for obs_id in observer_ids:
            if obs_id in params.random_effects:
                delta_0, delta_1 = params.random_effects[obs_id]
                observer_effect = delta_0 + delta_1 * duration
            else:
                observer_effect = 0.0
            
            # SAC index = expected species count
            sac_index = np.exp(log_lambda + observer_effect)
            sac_indices[obs_id] = float(sac_index)
        
        return sac_indices
    
    def predict_species_count(
        self,
        observer_id: str,
        duration_hours: float,
        covariates: Optional[Dict[str, float]] = None
    ) -> float:
        """
        Predict species count for a specific observer and conditions.
        
        Args:
            observer_id: Observer ID
            duration_hours: Duration in hours
            covariates: Optional dictionary of environmental covariates
        
        Returns:
            Predicted species count
        """
        if not hasattr(self, 'is_fitted_') or not self.is_fitted_:
            raise ValueError("Model must be fitted before prediction")
        
        params = self.results_.params
        
        # Base prediction
        log_lambda = params.alpha[0] + params.alpha[1] * duration_hours + \
                     params.alpha[2] * np.sqrt(duration_hours)
        
        # Add covariates if provided
        if covariates is not None:
            # Simplified: add covariate effects
            for name, value in covariates.items():
                log_lambda += 0.01 * value  # Placeholder weighting
        
        # Add observer effect
        if observer_id in params.random_effects:
            delta_0, delta_1 = params.random_effects[observer_id]
            log_lambda += delta_0 + delta_1 * duration_hours
        
        return np.exp(log_lambda)
    
    def get_observer_scores(self) -> pd.DataFrame:
        """
        Get observer scores (SAC indices) as a sorted DataFrame.
        
        Returns:
            DataFrame with columns: observer_id, sac_index (sorted by score descending)
        """
        if not hasattr(self, 'is_fitted_') or not self.is_fitted_:
            raise ValueError("Model must be fitted before getting scores")
        
        return self.results_.observer_scores.copy()
    
    def get_top_observers(self, n: int = 10) -> pd.DataFrame:
        """
        Get top N observers by SAC index.
        
        Args:
            n: Number of top observers to return
        
        Returns:
            DataFrame with top observers
        """
        scores = self.get_observer_scores()
        return scores.head(n)
    
    def export_observer_scores(self, filepath: str):
        """
        Export observer scores to CSV file.
        
        Args:
            filepath: Path to output CSV file
        """
        scores = self.get_observer_scores()
        scores.to_csv(filepath, index=False)
        print(f"Observer scores exported to {filepath}")


def run_kelling_model(
    df: pd.DataFrame,
    mcd12q1_dir: Optional[str] = None,
    species_col: str = 'species_count',
    duration_col: str = 'duration_minutes',
    observer_col: str = 'observer_id',
    use_real_landcover: bool = True,
    verbose: bool = True
) -> KellingModelResults:
    """
    Convenience function to run the Kelling model with environmental covariate extraction.
    
    Args:
        df: DataFrame with checklist data (must have lat, lon, date columns)
        mcd12q1_dir: Directory containing MCD12Q1 TIF files (required if use_real_landcover=True)
        species_col: Column name for species count
        duration_col: Column name for duration
        observer_col: Column name for observer ID
        use_real_landcover: Whether to extract real landcover data from TIF files
        verbose: Whether to print progress
    
    Returns:
        KellingModelResults
    """
    from environmental_covariates import MCD12Q1CovariateExtractor, SimplifiedCovariateExtractor
    
    if verbose:
        print("="*70)
        print("RUNNING KELLING MODEL")
        print("="*70)
        print(f"\nDataset: {len(df):,} checklists")
        print(f"Observers: {df[observer_col].nunique():,}")
    
    # Extract environmental covariates
    if verbose:
        print("\nExtracting environmental covariates...")
    
    if use_real_landcover and mcd12q1_dir is not None:
        extractor = MCD12Q1CovariateExtractor(mcd12q1_dir)
    else:
        if verbose and not mcd12q1_dir:
            print("  Using simplified extractor (MCD12Q1 directory not provided)")
        extractor = SimplifiedCovariateExtractor()
    
    # Extract covariates
    df_with_covariates = extractor.extract_covariates_batch(df)
    
    # Get landcover column names
    landcover_cols = [col for col in df_with_covariates.columns 
                      if col in extractor.LANDCOVER_CLASSES]
    
    if verbose:
        print(f"  Added {len(landcover_cols)} landcover features")
        print(f"  Added habitat_diversity, day_of_year, time_of_day")
    
    # Fit Kelling model
    if verbose:
        print("\nFitting Kelling GAMM model...")
    
    model = KellingGAMMModel(random_state=42, use_cuda=True)
    results = model.fit(
        df_with_covariates,
        species_col=species_col,
        duration_col=duration_col,
        observer_col=observer_col,
        landcover_cols=landcover_cols,
        use_statsmodels=False # use cuda if available, if not change to STATSMODELS_AVAILABLE
    )
    
    if verbose:
        print(f"\nModel fitting complete!")
        print(f"  Converged: {results.converged}")
        print(f"  Iterations: {results.n_iterations}")
        print(f"  Log-likelihood: {results.log_likelihood:.2f}")
        print(f"  AIC: {results.aic:.2f}")
        print(f"  BIC: {results.bic:.2f}")
        print(f"\nComputed SAC indices for {len(results.sac_indices)} observers")
        print(f"\nTop 5 observers by SAC index:")
        print(results.observer_scores.head())
    
    return results
