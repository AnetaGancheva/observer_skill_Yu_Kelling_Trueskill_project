
"""
Utility Functions for eBird Observer Skill Analysis

This module provides shared utility functions used across both TrueSkill and Yu+Kelling models:
- Column name normalization
- Mathematical functions for TrueSkill
- Column detection helpers
- Common data preprocessing utilities

Author: eBird Observer Skill Analysis Project
Date: November 2025
"""

import re
import numpy as np
import pandas as pd
from math import erf, sqrt, pi
from typing import Dict, Iterable, Optional, Any


# ============================================================
# Math Constants
# ============================================================

SQRT2 = sqrt(2.0)
SQRT2PI = sqrt(2.0 * pi)


# ============================================================
# Column Name Utilities
# ============================================================

def pythonize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert DataFrame column names to Python-friendly format (lowercase, snake_case).
    
    Handles duplicates by appending numeric suffixes. Returns a copy of the dataframe
    with normalized column names.
    
    Args:
        df: Input DataFrame with original column names
        
    Returns:
        DataFrame copy with pythonized column names
        
    Example:
        >>> df = pd.DataFrame({'First Name': [1, 2], 'Last Name': [3, 4]})
        >>> df_clean = pythonize_columns(df)
        >>> list(df_clean.columns)
        ['first_name', 'last_name']
    """
    def snake(name: str) -> str:
        """Convert a single name to snake_case."""
        s = re.sub(r"[^\w]+", "_", str(name).strip().lower())
        s = re.sub(r"_+", "_", s).strip("_")
        return s or "col"
    
    new_cols = []
    seen: Dict[str, int] = {}
    
    for c in df.columns:
        base = snake(c)
        n = seen.get(base, 0)
        seen[base] = n + 1
        new_cols.append(base if n == 0 else f"{base}_{n}")
    
    out = df.copy()
    out.columns = new_cols
    return out


# ============================================================
# Column Detection
# ============================================================

def detect_column(
    df: pd.DataFrame, 
    candidates: Iterable[str], 
    required: bool = True
) -> Optional[str]:
    """
    Detect first present column name from a list of candidates.
    
    Case-sensitive column matching. Useful for handling variations in
    eBird data format across different exports.
    
    Args:
        df: DataFrame to search in
        candidates: Iterable of candidate column names
        required: If True, raises KeyError when no candidate is found
        
    Returns:
        First matching column name, or None if not required and not found
        
    Raises:
        KeyError: If required=True and no candidate column is found
        
    Example:
        >>> df = pd.DataFrame({'obs_date': [1, 2]})
        >>> detect_column(df, ['observation_date', 'obs_date'])
        'obs_date'
    """
    for c in candidates:
        if c in df.columns:
            return c
    
    if required:
        raise KeyError(f"Could not find any of columns: {list(candidates)}")
    
    return None


# ============================================================
# Mathematical Functions for TrueSkill
# ============================================================

def std_norm_pdf(x: float | np.ndarray) -> float | np.ndarray:
    """
    Standard normal probability density function.
    
    Computes φ(x) = (1/√(2π)) * exp(-x²/2)
    
    Args:
        x: Input value(s)
        
    Returns:
        PDF value(s) at x
    """
    return np.exp(-0.5 * np.square(x)) / SQRT2PI


def std_norm_cdf(x: float | np.ndarray) -> float | np.ndarray:
    """
    Standard normal cumulative distribution function.
    
    Computes Φ(x) = 0.5 * (1 + erf(x/√2))
    
    Args:
        x: Input value(s)
        
    Returns:
        CDF value(s) at x
    """
    return 0.5 * (1.0 + erf(x / SQRT2))


def calc_draw_margin(
    draw_probability: float, 
    size: int, 
    beta: float
) -> float:
    """
    Convert draw probability to absolute draw margin ε.
    
    Uses inverse normal CDF to determine the threshold for declaring a draw
    based on the desired draw probability.
    
    Args:
        draw_probability: Target probability of observing a draw (0 to 1)
        size: Team size (typically 2 for 1v1 matches)
        beta: Skill class width parameter
        
    Returns:
        Absolute draw margin in rating points
        
    Example:
        >>> calc_draw_margin(0.10, 2, 25.0/6.0)
        # Returns epsilon for 10% draw probability
    """
    from scipy.stats import norm
    return norm.ppf((draw_probability + 1) / 2.0) * sqrt(size) * beta


# ============================================================
# TrueSkill Update Functions (v and w functions)
# ============================================================

def v_win(t: float, draw_margin: float = 0.0) -> float:
    """
    Compute v-function for winner in TrueSkill EP update.
    
    This is the additive correction term for the mean when team A wins.
    
    Args:
        t: Performance difference (muA - muB) / c
        draw_margin: Normalized draw margin
        
    Returns:
        v-function value
    """
    x = t - draw_margin
    denom = std_norm_cdf(x)
    return (std_norm_pdf(x) / denom) if denom else -x


def w_win(t: float, draw_margin: float = 0.0) -> float:
    """
    Compute w-function for winner in TrueSkill EP update.
    
    This is the multiplicative correction term for the variance when team A wins.
    
    Args:
        t: Performance difference (muA - muB) / c
        draw_margin: Normalized draw margin
        
    Returns:
        w-function value (clamped to [1e-12, 1-1e-12] for stability)
    """
    x = t - draw_margin
    v = v_win(t, draw_margin)
    w = v * (v + x)
    # Clamp for numerical stability
    return max(1e-12, min(w, 1.0 - 1e-12))


def v_draw(t: float, draw_margin: float) -> float:
    """
    Compute v-function for draw in TrueSkill EP update.
    
    This is the additive correction term for the mean when the match is a draw.
    
    Args:
        t: Performance difference (muA - muB) / c
        draw_margin: Normalized draw margin
        
    Returns:
        v-function value for draw
    """
    abs_diff = abs(t)
    a = draw_margin - abs_diff
    b = -draw_margin - abs_diff
    denom = std_norm_cdf(a) - std_norm_cdf(b)
    numer = std_norm_pdf(b) - std_norm_pdf(a)
    base = (numer / denom) if denom else a
    return base * (-1.0 if t < 0 else +1.0)


def w_draw(t: float, draw_margin: float) -> float:
    """
    Compute w-function for draw in TrueSkill EP update.
    
    This is the multiplicative correction term for the variance when the match is a draw.
    
    Args:
        t: Performance difference (muA - muB) / c
        draw_margin: Normalized draw margin
        
    Returns:
        w-function value (clamped to [1e-12, 1-1e-12] for stability)
    """
    abs_diff = abs(t)
    a = draw_margin - abs_diff
    b = -draw_margin - abs_diff
    denom = std_norm_cdf(a) - std_norm_cdf(b)
    
    if not denom:
        return 1e-12
    
    v = v_draw(abs_diff, draw_margin)
    w = (v ** 2) + (a * std_norm_pdf(a) - b * std_norm_pdf(b)) / denom
    return max(1e-12, min(w, 1.0 - 1e-12))


def win_probability(
    muA: float, 
    sigA: float, 
    muB: float, 
    sigB: float, 
    beta: float
) -> float:
    """
    Compute P(A wins) ignoring draws (binary A vs not-A).
    
    Uses the standard Gaussian CDF approximation for the probability that
    player A's performance exceeds player B's performance.
    
    Args:
        muA: Player A's skill mean
        sigA: Player A's skill std deviation
        muB: Player B's skill mean
        sigB: Player B's skill std deviation
        beta: Skill class width parameter
        
    Returns:
        Probability that A wins (0 to 1)
        
    Example:
        >>> p = win_probability(30.0, 5.0, 25.0, 5.0, 4.17)
        >>> print(f"P(A wins) = {p:.3f}")
    """
    delta_mu = muA - muB
    denom = sqrt(2*(beta**2) + sigA**2 + sigB**2)
    return std_norm_cdf(delta_mu / denom)


# ============================================================
# Data Parsing Utilities
# ============================================================

def parse_time_column(series: pd.Series) -> pd.Series:
    """
    Parse time column with explicit formats (no dateutil fallback).
    
    Tries multiple time formats commonly found in eBird data:
    - HH:MM:SS
    - HH:MM
    - HH:MM:SS AM/PM
    - HH:MM AM/PM
    
    Args:
        series: Pandas Series containing time strings
        
    Returns:
        Pandas Series with parsed datetime64[ns] values
        
    Example:
        >>> times = pd.Series(['07:30:00', '14:15', '8:45 AM'])
        >>> parse_time_column(times)
        # Returns Series with parsed times
    """
    tcol = series.astype(str).str.strip().replace({
        "": np.nan, 
        "nan": np.nan, 
        "NaT": np.nan
    })
    
    tt = pd.Series(pd.NaT, index=tcol.index, dtype="datetime64[ns]")
    
    for fmt in ("%H:%M:%S", "%H:%M", "%I:%M:%S %p", "%I:%M %p"):
        mask = tt.isna() & tcol.notna()
        if not mask.any():
            break
        parsed = pd.to_datetime(tcol[mask], format=fmt, errors="coerce")
        tt.loc[mask] = parsed
    
    return tt


# ============================================================
# Miscellaneous Utilities
# ============================================================

def safe_divide(
    numerator: float | np.ndarray, 
    denominator: float | np.ndarray, 
    default: float = 0.0
) -> float | np.ndarray:
    """
    Safely divide with default value for division by zero.
    
    Args:
        numerator: Numerator value(s)
        denominator: Denominator value(s)
        default: Default value to use when denominator is zero
        
    Returns:
        Division result or default value
        
    Example:
        >>> safe_divide(10, 2)
        5.0
        >>> safe_divide(10, 0, default=np.nan)
        nan
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        result = np.divide(numerator, denominator)
        if isinstance(result, np.ndarray):
            result[~np.isfinite(result)] = default
        elif not np.isfinite(result):
            result = default
    return result


def bootstrap_ci(
    data: np.ndarray, 
    statistic: callable = np.mean, 
    n_bootstrap: int = 1000, 
    confidence: float = 0.95,
    random_state: Optional[int] = None
) -> tuple[float, float]:
    """
    Calculate bootstrap confidence interval for a statistic.
    
    Args:
        data: Input data array
        statistic: Function to compute statistic (default: np.mean)
        n_bootstrap: Number of bootstrap samples
        confidence: Confidence level (default: 0.95 for 95% CI)
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (lower_bound, upper_bound) for confidence interval
        
    Example:
        >>> data = np.random.normal(10, 2, 100)
        >>> lower, upper = bootstrap_ci(data, statistic=np.mean)
    """
    rng = np.random.default_rng(random_state)
    bootstrapped_stats = []
    
    n = len(data)
    for _ in range(n_bootstrap):
        sample = rng.choice(data, size=n, replace=True)
        bootstrapped_stats.append(statistic(sample))
    
    alpha = 1 - confidence
    lower = np.percentile(bootstrapped_stats, 100 * alpha / 2)
    upper = np.percentile(bootstrapped_stats, 100 * (1 - alpha / 2))
    
    return float(lower), float(upper)
