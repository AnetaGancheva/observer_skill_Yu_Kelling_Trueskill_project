"""
TrueSkill Rating System for eBird Observers

Implements Microsoft's TrueSkill rating system adapted for citizen science:
- Bayesian skill tracking over time
- Accounts for uncertainty (σ) and skill level (μ)
- Match construction from shared hotspot-day observations
- Adaptive train/test splits
- Conservative skill scores (μ - 3σ)

The TrueSkill model treats each observer as having a latent skill N(μ, σ²).
When two observers visit the same hotspot on the same day, we create a "match"
where the outcome is determined by their residualized species counts.

Author: eBird Observer Skill Analysis Project
Date: November 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
from scipy import stats
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import calinski_harabasz_score
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score, log_loss


from utils import (
    v_win, w_win, v_draw, w_draw, 
    calc_draw_margin, win_probability
)


# ============================================================
# Configuration
# ============================================================

@dataclass
class TrueSkillConfig:
    """Configuration for TrueSkill model."""
    # TrueSkill hyperparameters
    MU0: float = 25.0
    SIGMA0: float = 25.0 / 3.0
    BETA: float = 25.0 / 6.0
    TAU: float = 25.0 / 300.0
    MIN_SIGMA: float = None  # Set in __post_init__
    
    # Match construction
    DRAW_MARGIN_SD: float = 0.15
    SIZE: int = 2
    
    def __post_init__(self):
        if self.MIN_SIGMA is None:
            self.MIN_SIGMA = max(self.SIGMA0 / 100.0, self.TAU)


# ============================================================
# TrueSkill Update
# ============================================================

def trueskill_update(
    muA: float, sigA: float, muB: float, sigB: float,
    beta: float, tau: float, outcome: str,
    draw_probability: float, size: int, min_sigma: float
) -> Tuple[float, float, float, float]:
    """
    Single 1v1 Expectation Propagation (EP) update for TrueSkill.
    
    Updates ratings for two players (A and B) based on match outcome.
    Implements the full TrueSkill algorithm with draws.
    
    Args:
        muA: Player A's current skill mean
        sigA: Player A's current skill std deviation
        muB: Player B's current skill mean
        sigB: Player B's current skill std deviation
        beta: Skill class width (performance variability)
        tau: Dynamics factor (skill drift per time unit)
        outcome: Match outcome: "A" (A wins), "B" (B wins), or "draw"
        draw_probability: Probability of declaring a draw
        size: Team size (typically 2 for 1v1)
        min_sigma: Minimum allowed sigma (prevents collapse)
        
    Returns:
        Tuple of (muA_new, sigA_new, muB_new, sigB_new)
        
    Example:
        >>> muA, sigA, muB, sigB = trueskill_update(
        ...     25.0, 8.33, 25.0, 8.33, 
        ...     beta=4.17, tau=0.083, outcome="A",
        ...     draw_probability=0.10, size=2, min_sigma=0.083
        ... )
    """
    # Dynamic drift
    sigA2 = sigA * sigA + tau * tau
    sigB2 = sigB * sigB + tau * tau

    c2 = 2 * beta * beta + sigA2 + sigB2
    c = np.sqrt(c2)
    t = (muA - muB) / c

    eps_abs = calc_draw_margin(draw_probability, size, beta)
    eps_norm = eps_abs / c

    if outcome == "A":
        v = v_win(t, eps_norm)
        w = w_win(t, eps_norm)
        s = +1.0
        muA_new = muA + (sigA2 / c) * v * s
        muB_new = muB - (sigB2 / c) * v * s
    elif outcome == "B":
        v = v_win(-t, eps_norm)
        w = w_win(-t, eps_norm)
        s = -1.0
        muA_new = muA + (sigA2 / c) * v * s
        muB_new = muB - (sigB2 / c) * v * s
    else:  # draw
        v = v_draw(t, eps_norm)
        w = w_draw(t, eps_norm)
        muA_new = muA + (sigA2 / c) * v
        muB_new = muB - (sigB2 / c) * v

    sigA2_new = sigA2 * (1.0 - (sigA2 / c2) * w)
    sigB2_new = sigB2 * (1.0 - (sigB2 / c2) * w)
    sigA_new = max(np.sqrt(max(sigA2_new, 1e-16)), min_sigma)
    sigB_new = max(np.sqrt(max(sigB2_new, 1e-16)), min_sigma)
    
    return muA_new, sigA_new, muB_new, sigB_new


# ============================================================
# Match Construction
# ============================================================

def build_matches(
    chk: pd.DataFrame, 
    draw_margin_sd: float = 0.15
) -> pd.DataFrame:
    """
    Pair observers who shared the same hotspot & day; label outcome by residual z-gap.
    
    Creates "matches" between observers who visited the same location on the same day.
    The outcome is determined by comparing their standardized residuals:
    - If |diff| <= draw_margin_sd: draw
    - If diff > 0: A wins
    - If diff < 0: B wins
    
    Args:
        chk: Checklist dataframe with resid_std column
        draw_margin_sd: Threshold for declaring a draw (in z-score units)
        
    Returns:
        DataFrame with columns: event_time, A, B, A_resid, B_resid, outcome
        
    Example:
        >>> matches = build_matches(checklists, draw_margin_sd=0.15)
        >>> print(matches[['A', 'B', 'outcome']].head())
    """
    chk = chk.copy()
    chk["day"] = chk["date"].dt.date
    pairs: List[dict] = []
    
    for (_, _day), g in chk.groupby(["locality_id", "day"], sort=False):
        if g["observer_id"].nunique() < 2:
            continue
        g2 = g[["observer_id", "resid_std", "date"]].reset_index(drop=True)
        n = len(g2)
        
        # Dense pairing
        for i in range(n):
            for j in range(i+1, n):
                a = g2.loc[i]
                b = g2.loc[j]
                diff = float(a["resid_std"] - b["resid_std"])
                
                if abs(diff) <= draw_margin_sd:
                    outcome = "draw"
                elif diff > 0:
                    outcome = "A"
                else:
                    outcome = "B"
                
                pairs.append({
                    "event_time": min(a["date"], b["date"]),
                    "A": a["observer_id"], 
                    "B": b["observer_id"],
                    "A_resid": float(a["resid_std"]), 
                    "B_resid": float(b["resid_std"]),
                    "outcome": outcome
                })
    
    matches = pd.DataFrame(pairs).sort_values("event_time").reset_index(drop=True)
    return matches


def choose_adaptive_test_split(
    matches: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """
    Adaptive, time-based TEST split that works for any duration.
    
    Strategy:
    - If span >= 3 years: last 6 calendar months are TEST
    - If 1–3 years: last 3 months
    - Else: last 20% of days, at least 14 days, at most 40% test
    
    Args:
        matches: DataFrame with event_time column
        
    Returns:
        Tuple of (m_train, m_test, cutoff_timestamp)
        
    Example:
        >>> m_train, m_test, cutoff = choose_adaptive_test_split(matches)
        >>> print(f"Train: {len(m_train)}, Test: {len(m_test)}")
    """
    if matches.empty:
        return matches.copy(), matches.copy(), pd.NaT

    ts = pd.to_datetime(matches["event_time"])
    start, end = ts.min(), ts.max()
    span_days = (end - start).days + 1

    if span_days >= 365 * 3:
        cutoff = end - pd.DateOffset(months=6)
    elif span_days >= 365:
        cutoff = end - pd.DateOffset(months=3)
    else:
        unique_days = np.array(sorted(pd.to_datetime(matches["event_time"]).dt.normalize().unique()))
        k = max(int(0.2 * len(unique_days)), 14)
        k = min(k, int(0.4 * len(unique_days))) if len(unique_days) >= 5 else k
        cutoff = unique_days[-k] if k < len(unique_days) else unique_days[0]

    m_train = matches[ts < cutoff].copy()
    m_test = matches[ts >= cutoff].copy()
    
    return m_train, m_test, pd.to_datetime(cutoff)


# ============================================================
# Training and Evaluation
# ============================================================

def calibrate_draw_probability(m_train: pd.DataFrame) -> float:
    """
    Calculate draw probability from training data using Beta-Binomial model.
    
    Uses informative prior: Beta(5, 15) → mean=0.25
    (typical bird observation agreement rate)
    
    Args:
        m_train: Training matches dataframe with outcome column
        
    Returns:
        Posterior mean draw probability (clipped to [1e-6, 0.49])
        
    Example:
        >>> draw_prob = calibrate_draw_probability(m_train)
        >>> print(f"Draw probability: {draw_prob:.3f}")
    """
    outcomes = m_train["outcome"].values
    is_draw = (outcomes == "draw")
    n_draws = np.sum(is_draw)
    n_total = len(outcomes)
    
    # Beta-Binomial with informative prior
    alpha_prior, beta_prior = 5.0, 15.0
    alpha_post = alpha_prior + n_draws
    beta_post = beta_prior + (n_total - n_draws)
    
    posterior = stats.beta(alpha_post, beta_post)
    draw_prob = posterior.mean()
    
    # Conservative clipping
    draw_prob = np.clip(draw_prob, 1e-6, 0.49)
    
    return float(draw_prob)


def run_trueskill_stream(
    m_train: pd.DataFrame, 
    draw_prob: float,
    config: TrueSkillConfig
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Online TrueSkill updates over training matches.
    
    Processes matches sequentially, updating ratings after each match.
    
    Args:
        m_train: Training matches dataframe
        draw_prob: Calibrated draw probability
        config: TrueSkill configuration
        
    Returns:
        Tuple of (ratings_mu, ratings_sigma) dictionaries
        
    Example:
        >>> config = TrueSkillConfig()
        >>> ratings_mu, ratings_sigma = run_trueskill_stream(m_train, 0.10, config)
    """
    ratings_mu: Dict[str, float] = {}
    ratings_sigma: Dict[str, float] = {}
    
    def _get(pid: str) -> Tuple[float, float]:
        return ratings_mu.get(pid, config.MU0), ratings_sigma.get(pid, config.SIGMA0)

    for _, r in m_train.iterrows():
        a, b, outcome = r["A"], r["B"], r["outcome"]
        muA, sigA = _get(a)
        muB, sigB = _get(b)
        
        muA, sigA, muB, sigB = trueskill_update(
            muA, sigA, muB, sigB, 
            beta=config.BETA, tau=config.TAU,
            outcome=outcome, draw_probability=draw_prob, 
            size=config.SIZE, min_sigma=config.MIN_SIGMA
        )
        
        ratings_mu[a], ratings_sigma[a] = muA, sigA
        ratings_mu[b], ratings_sigma[b] = muB, sigB
    
    return ratings_mu, ratings_sigma


def evaluate_logloss(
    m_test: pd.DataFrame, 
    ratings_mu: Dict[str, float], 
    ratings_sigma: Dict[str, float],
    config: TrueSkillConfig
) -> Optional[float]:
    """
    Binary A-win vs not log-loss on TEST set.
    
    Args:
        m_test: Test matches dataframe
        ratings_mu: Skill means dictionary
        ratings_sigma: Skill sigmas dictionary
        config: TrueSkill configuration
        
    Returns:
        Log-loss value, or None if insufficient data
        
    Example:
        >>> ll = evaluate_logloss(m_test, ratings_mu, ratings_sigma, config)
        >>> print(f"Log-loss: {ll:.4f}")
    """
    if m_test.empty:
        return None
    
    y_true, y_pred = [], []
    
    for _, r in m_test.iterrows():
        a, b, outcome = r["A"], r["B"], r["outcome"]
        muA = ratings_mu.get(a, config.MU0)
        sigA = ratings_sigma.get(a, config.SIGMA0)
        muB = ratings_mu.get(b, config.MU0)
        sigB = ratings_sigma.get(b, config.SIGMA0)
        
        pA = win_probability(muA, sigA, muB, sigB, beta=config.BETA)
        y_true.append(1 if outcome == "A" else 0)
        y_pred.append(pA)
    
    if len(y_true) < 2:
        return None
    
    from sklearn.metrics import log_loss
    y_pred = np.clip(np.asarray(y_pred, float), 1e-9, 1 - 1e-9)
    return float(log_loss(y_true, y_pred, labels=[0, 1]))


def ratings_table(
    ratings_mu: Dict[str, float], 
    ratings_sigma: Dict[str, float], 
    chk: pd.DataFrame
) -> pd.DataFrame:
    """
    Assemble leaderboard with conservative scores and checklist counts.
    
    Args:
        ratings_mu: Skill means dictionary
        ratings_sigma: Skill sigmas dictionary
        chk: Checklists dataframe
        
    Returns:
        DataFrame with columns: observer, mu, sigma, conservative, n_checklists
        Sorted by conservative score (μ - 3σ) descending
        
    Example:
        >>> leaderboard = ratings_table(ratings_mu, ratings_sigma, checklists)
        >>> print(leaderboard.head(10))
    """
    rows = []
    for pid, mu in ratings_mu.items():
        sigma = ratings_sigma.get(pid, 8.33)
        rows.append({
            "observer": pid, 
            "mu": mu, 
            "sigma": sigma, 
            "conservative": mu - 3*sigma
        })
    
    tab = (pd.DataFrame(rows)
            .merge(chk.groupby("observer_id").agg(n_checklists=("SEI", "nunique")).reset_index()
                     .rename(columns={"observer_id": "observer"}),
                   on="observer", how="left")
            .sort_values(["conservative", "mu"], ascending=False))
    
    return tab


# ============================================================
# Location Pipeline
# ============================================================

def run_location_pipeline(
    df_raw: pd.DataFrame,
    location_name: str,
    flyway_map: Dict[str, str],
    config: TrueSkillConfig,
    per_flyway: bool = True
) -> Dict[str, dict]:
    """
    Run full TrueSkill pipeline for a location.
    
    Args:
        df_raw: Raw eBird dataframe
        location_name: Name of location (e.g., "Bulgaria", "New_York")
        flyway_map: State to flyway mapping
        config: TrueSkill configuration
        per_flyway: If True, analyze each flyway separately
        
    Returns:
        Dictionary mapping flyway/group to results dict with keys:
            location, group, n_checklists, n_matches, train_matches, test_matches,
            cutoff, draw_prob_train, logloss_test, ratings
            
    Example:
        >>> results = run_location_pipeline(df, "Bulgaria", flyway_map, config)
        >>> for flyway, res in results.items():
        ...     print(f"{flyway}: {len(res['ratings'])} observers")
    """
    from data_preprocessing import preprocess_ebd, build_checklists, PreprocessConfig
    
    out: Dict[str, dict] = {}

    preproc_config = PreprocessConfig(
        category_scope={"species", "issf"},
        use_complete=True,
        max_duration=120.0
    )
    
    df_norm = preprocess_ebd(df_raw, flyway_map, preproc_config)
    chk_all = build_checklists(df_norm)

    def _run(chk_subset: pd.DataFrame, label: str):
        matches = build_matches(chk_subset, draw_margin_sd=config.DRAW_MARGIN_SD)
        m_train, m_test, cutoff = choose_adaptive_test_split(matches)
        draw_prob = calibrate_draw_probability(m_train)
        r_mu, r_sig = run_trueskill_stream(m_train, draw_prob, config)
        ll = evaluate_logloss(m_test, r_mu, r_sig, config)
        tab = ratings_table(r_mu, r_sig, chk_subset)
        
        return {
            "location": location_name,
            "group": label,
            "n_checklists": int(chk_subset["SEI"].nunique()),
            "n_matches": int(matches.shape[0]),
            "train_matches": int(m_train.shape[0]),
            "test_matches": int(m_test.shape[0]),
            "cutoff": cutoff,
            "draw_prob_train": draw_prob,
            "logloss_test": ll,
            "ratings": tab
        }

    if per_flyway:
        for fly, g in chk_all.groupby("flyway", dropna=False):
            if g["observer_id"].nunique() >= 2:
                out[str(fly)] = _run(g, label=str(fly))
    else:
        out["all"] = _run(chk_all, label="all")

    return out



# ====
# Location and Merged Dataset Functions
# ====

def run_trueskill_for_location(
    df: pd.DataFrame,
    location_name: str,
    flyway_map: Dict[str, str],
    config: TrueSkillConfig,
    per_flyway: bool = False,
    verbose: bool = True
) -> Dict:
    """
    Run TrueSkill model on data from a single location.
    
    Args:
        df: eBird DataFrame for the location
        location_name: Name of the location
        flyway_map: Mapping from state code to flyway name
        config: TrueSkill configuration
        per_flyway: Whether to analyze each flyway separately
        verbose: Whether to print progress information
        
    Returns:
        Dictionary containing:
        - location: Location name
        - checklists: Checklist-level dataframe
        - matches: All matches dataframe
        - train_matches: Training matches
        - test_matches: Test matches
        - cutoff: Train/test cutoff timestamp
        - draw_prob: Calibrated draw probability
        - ratings_mu: Final skill means
        - ratings_sigma: Final skill sigmas
        - ratings: Ratings leaderboard
        - logloss: Test set log-loss
    """
    from data_preprocessing import preprocess_ebd, build_checklists, PreprocessConfig
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"RUNNING TRUESKILL MODEL FOR: {location_name}")
        print(f"{'='*70}\n")
    
    # Preprocess data
    preproc_config = PreprocessConfig(
        category_scope={"species", "issf"},
        use_complete=True,
        max_duration=120.0
    )
    
    df_norm = preprocess_ebd(df, flyway_map, preproc_config)
    
    if verbose:
        print(f"Preprocessed data: {len(df_norm):,} observations")
    
    # Build checklists
    chk = build_checklists(df_norm)
    
    if verbose:
        print(f"Built {len(chk):,} checklists from {chk['observer_id'].nunique():,} observers")
    
    # Build matches
    matches = build_matches(chk, draw_margin_sd=config.DRAW_MARGIN_SD)
    
    if verbose:
        print(f"Created {len(matches):,} matches")
    
    # Split train/test
    m_train, m_test, cutoff = choose_adaptive_test_split(matches)
    
    if verbose:
        print(f"Train matches: {len(m_train):,}")
        print(f"Test matches: {len(m_test):,}")
        print(f"Cutoff: {cutoff}")
    
    # Calibrate draw probability
    draw_prob = calibrate_draw_probability(m_train)
    
    if verbose:
        print(f"Calibrated draw probability: {draw_prob:.4f}")
    
    # Run TrueSkill
    ratings_mu, ratings_sigma = run_trueskill_stream(m_train, draw_prob, config)
    
    if verbose:
        print(f"Trained TrueSkill on {len(ratings_mu):,} observers")
    
    # Evaluate
    ll = evaluate_logloss(m_test, ratings_mu, ratings_sigma, config)
    
    if verbose and ll is not None:
        print(f"Test log-loss: {ll:.4f}")
    
    # Create leaderboard
    ratings = ratings_table(ratings_mu, ratings_sigma, chk)
    
    return {
        'location': location_name,
        'checklists': chk,
        'matches': matches,
        'train_matches': m_train,
        'test_matches': m_test,
        'cutoff': cutoff,
        'draw_prob': draw_prob,
        'ratings_mu': ratings_mu,
        'ratings_sigma': ratings_sigma,
        'ratings': ratings,
        'logloss': ll
    }


def run_trueskill_for_merged_locations(
    dfs: Dict[str, pd.DataFrame],
    flyway_maps: Dict[str, Dict[str, str]],
    config: TrueSkillConfig,
    verbose: bool = True
) -> Dict:
    """
    Run TrueSkill model on merged data from multiple locations.
    
    Args:
        dfs: Dictionary mapping location names to DataFrames
        flyway_maps: Dictionary mapping location names to flyway maps
        config: TrueSkill configuration
        verbose: Whether to print progress information
        
    Returns:
        Dictionary containing model results for merged dataset
    """
    from data_preprocessing import preprocess_ebd, build_checklists, PreprocessConfig
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"RUNNING TRUESKILL MODEL FOR MERGED LOCATIONS")
        print(f"Locations: {', '.join(dfs.keys())}")
        print(f"{'='*70}\n")
    
    # Preprocess and merge data
    preproc_config = PreprocessConfig(
        category_scope={"species", "issf"},
        use_complete=True,
        max_duration=120.0
    )
    
    all_checklists = []
    
    for loc_name, df in dfs.items():
        flyway_map = flyway_maps.get(loc_name, {})
        df_norm = preprocess_ebd(df, flyway_map, preproc_config)
        chk_loc = build_checklists(df_norm)
        chk_loc['location'] = loc_name
        all_checklists.append(chk_loc)
        
        if verbose:
            print(f"{loc_name}: {len(chk_loc):,} checklists")
    
    # Merge all checklists
    chk = pd.concat(all_checklists, ignore_index=True)
    
    if verbose:
        print(f"\nMerged: {len(chk):,} total checklists from {chk['observer_id'].nunique():,} observers")
    
    # Build matches
    matches = build_matches(chk, draw_margin_sd=config.DRAW_MARGIN_SD)
    
    if verbose:
        print(f"Created {len(matches):,} matches")
    
    # Split train/test
    m_train, m_test, cutoff = choose_adaptive_test_split(matches)
    
    if verbose:
        print(f"Train matches: {len(m_train):,}")
        print(f"Test matches: {len(m_test):,}")
        print(f"Cutoff: {cutoff}")
    
    # Calibrate draw probability
    draw_prob = calibrate_draw_probability(m_train)
    
    if verbose:
        print(f"Calibrated draw probability: {draw_prob:.4f}")
    
    # Run TrueSkill
    ratings_mu, ratings_sigma = run_trueskill_stream(m_train, draw_prob, config)
    
    if verbose:
        print(f"Trained TrueSkill on {len(ratings_mu):,} observers")
    
    # Evaluate
    ll = evaluate_logloss(m_test, ratings_mu, ratings_sigma, config)
    
    if verbose and ll is not None:
        print(f"Test log-loss: {ll:.4f}")
    
    # Create leaderboard
    ratings = ratings_table(ratings_mu, ratings_sigma, chk)
    
    return {
        'location': 'Merged',
        'checklists': chk,
        'matches': matches,
        'train_matches': m_train,
        'test_matches': m_test,
        'cutoff': cutoff,
        'draw_prob': draw_prob,
        'ratings_mu': ratings_mu,
        'ratings_sigma': ratings_sigma,
        'ratings': ratings,
        'logloss': ll
    }


def cluster_trueskill_ratings_gmm(
    ratings: pd.DataFrame,
    n_components: int | None = None,
    max_components: int = 5,
    feature_cols: tuple[str, ...] = ("conservative", "sigma"),
    random_state: int = 42,
    selection: str = "ch",   # "bic" or "ch"
) -> tuple[pd.DataFrame, dict]:
    """
    Cluster TrueSkill ratings using a Gaussian Mixture Model (GMM).

    selection: 
        - "bic": choose K with lowest BIC
        - "ch" : choose K with highest Calinski-Harabasz score
    """
    df = ratings.copy()
    X = df.loc[:, feature_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    K_values: list[int]
    crit_values: list[float]
    models: list[GaussianMixture]

    if n_components is None:
        K_values = list(range(2, max_components + 1))
        crit_values = []
        models = []

        for K in K_values:
            gm = GaussianMixture(
                n_components=K,
                random_state=random_state,
                covariance_type="full",
            )
            gm.fit(X_scaled)

            if selection == "bic":
                score = -gm.bic(X_scaled)  # higher is better if we negate
            elif selection == "ch":
                labels = gm.predict(X_scaled)
                score = calinski_harabasz_score(X_scaled, labels)
            else:
                raise ValueError(f"Unknown selection='{selection}'")

            crit_values.append(score)
            models.append(gm)

        if selection == "bic":
            best_idx = int(np.argmax(crit_values))  # BIC negated
        else:  # "ch"
            best_idx = int(np.argmax(crit_values))

        best_K = K_values[best_idx]
        best_model = models[best_idx]
    else:
        best_K = n_components
        gm = GaussianMixture(
            n_components=n_components,
            random_state=random_state,
            covariance_type="full",
        )
        gm.fit(X_scaled)
        best_model = gm
        K_values = [n_components]
        if selection == "bic":
            crit_values = [-best_model.bic(X_scaled)]
        elif selection == "ch":
            labels = best_model.predict(X_scaled)
            crit_values = [calinski_harabasz_score(X_scaled, labels)]
        else:
            raise ValueError(f"Unknown selection='{selection}'")

    # Predict cluster labels
    df["ts_cluster_raw"] = best_model.predict(X_scaled)

    # Order clusters by mean conservative score (descending)
    cluster_means = (
        df.groupby("ts_cluster_raw")["conservative"]
        .mean()
        .sort_values(ascending=False)
    )
    mapping = {old: new for new, old in enumerate(cluster_means.index)}
    df["ts_cluster"] = df["ts_cluster_raw"].map(mapping)

    info = {
        "K_values": K_values,
        "crit_values": crit_values,
        "best_K": best_K,
        "feature_cols": feature_cols,
        "selection": selection,
        "model": best_model,
    }
    return df, info