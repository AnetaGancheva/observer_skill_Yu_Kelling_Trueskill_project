"""
Data Preprocessing Module for eBird Data

Handles loading, cleaning, and preparing eBird EBD (Basic Dataset) data for both
TrueSkill and Yu+Kelling observer skill models.

This module provides:
1. EBD data loading and column normalization
2. Quality filtering (duration, completeness, protocol)
3. Checklist aggregation and species richness calculation
4. Feature engineering for models
5. Residualization for TrueSkill matches

Author: eBird Observer Skill Analysis Project
Date: November 2025
"""

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Set

from utils import (
    pythonize_columns, 
    detect_column, 
    parse_time_column
)


from typing import Dict, Mapping, Any, Optional, Set


class PreprocessConfig:
    """Configuration for eBird data preprocessing."""
    category_scope: Optional[Set[str]] = None
    use_complete: bool = True
    max_duration: float = 120.0
    min_checklists: int = 20


def build_flyway_map_from_config(config: Mapping[str, Any]) -> Dict[str, str]:
    """
    Build a state_code -> flyway_name mapping from the YAML config.

    The config is expected to have:
      - config["flyways"]["via_pontica"]      -> list of BG state codes
      - config["flyways"]["via_aristotelis"]  -> list of BG state codes
      - config["state_names"]                 -> mapping of BG state codes to names

    All other Bulgarian states in state_names are assigned to 'Via_Balcanica'.
    Non-BG states are handled downstream in preprocess_ebd (as 'non_BG' or 'unknown_BG').
    """
    fly_cfg = config.get("flyways", {})
    state_names = config.get("state_names", {})

    via_pontica_states = fly_cfg.get("via_pontica", [])
    via_arist_states = fly_cfg.get("via_aristotelis", [])

    # All BG states from the mapping
    all_bg_states = list(state_names.keys())

    # via_balcanica = all BG states not in the other two flyways
    via_balcanica_states = [
        s for s in all_bg_states if s not in via_pontica_states + via_arist_states
    ]

    mapping: Dict[str, str] = {}

    for s in via_pontica_states:
        mapping[s] = "via_pontica"
    for s in via_arist_states:
        mapping[s] = "via_aristotelis"
    for s in via_balcanica_states:
        mapping[s] = "via_balcanica"

    return mapping




# ============================================================
# Configuration
# ============================================================

@dataclass
class PreprocessConfig:
    """Configuration for eBird data preprocessing."""
    category_scope: Optional[Set[str]] = None
    use_complete: bool = True
    max_duration: float = 120.0
    min_checklists: int = 20


# ============================================================
# EBD Data Loading
# ============================================================

def load_ebird_data(
    filepath: str,
    verbose: bool = True,
    config: Optional[Mapping[str, Any]] = None,
    yu_style_filter: bool = False,
) -> pd.DataFrame:
    """
    Load eBird data from tab-delimited file and optionally perform
    full preprocessing for TrueSkill and Yu+Kelling.

    Behavior
    --------
    - If `config` is None:
        * Load file, pythonize column names, and return (backwards-compatible).
    - If `config` is provided:
        * Build flyway_map from config["flyways"] and config["state_names"].
        * Build a PreprocessConfig from the 'trueskill' and 'yu_kelling' sections.
        * Run `preprocess_ebd` to normalize columns, filter basic quality,
          and assign flyways.
        * If `yu_style_filter=True`, apply additional Yu-style filters
          via `filter_and_clean_data` (min_checklists, max_duration_hours, etc.).

    Parameters
    ----------
    filepath : str
        Path to eBird EBD file (.txt format).
    verbose : bool, default True
        Whether to print loading and preprocessing information.
    config : mapping, optional
        Parsed YAML configuration dictionary containing at least:
        - 'trueskill' → CATEGORY_SCOPE, USE_COMPLETE, MAX_DURATION
        - 'yu_kelling' → MIN_CHECKLISTS, MAX_DURATION_HOURS
        - 'flyways' and 'state_names' for flyway mapping.
    yu_style_filter : bool, default False
        If True, apply Yu-style filters on top of the normalized dataset.

    Returns
    -------
    pd.DataFrame
        - If config is None:
            raw dataframe with pythonized column names.
        - If config is provided and yu_style_filter is False:
            normalized dataframe with flyways (suitable for TrueSkill).
        - If config is provided and yu_style_filter is True:
            normalized + Yu-filtered dataframe (suitable for Yu+Kelling,
            and also usable for TrueSkill).
    """
    if verbose:
        print(f"Loading eBird data from: {filepath}")

    # 1) Load raw file as strings
    df = pd.read_csv(
        filepath,
        sep="\t",
        low_memory=False,
        dtype=str,
        keep_default_na=False,
    )

    # 2) Pythonize column names once
    df = pythonize_columns(df)

    if verbose:
        print(f"Loaded {len(df):,} observations")
        print(f"Original columns (pythonized): {len(df.columns)}")
        print(f"Sample columns: {list(df.columns[:5])}")

    # If no config provided → behave like the old loader
    if config is None:
        if verbose:
            print("No config provided → returning raw pythonized dataframe.")
        return df

    # 3) Build flyway map from config
    flyway_map = build_flyway_map_from_config(config)

    # 4) Build PreprocessConfig from YAML
    ts_cfg = config.get("trueskill", {})
    yk_cfg = config.get("yu_kelling", {})

    pre_cfg = PreprocessConfig()
    pre_cfg.category_scope = set(ts_cfg.get("CATEGORY_SCOPE", []))
    pre_cfg.use_complete = bool(ts_cfg.get("USE_COMPLETE", True))
    pre_cfg.max_duration = float(ts_cfg.get("MAX_DURATION", 120.0))
    pre_cfg.min_checklists = int(yk_cfg.get("MIN_CHECKLISTS", 20))

    if verbose:
        print("\nPreprocessing for TrueSkill / Yu+Kelling (common steps)...")
        print(f"  category_scope   = {pre_cfg.category_scope}")
        print(f"  use_complete     = {pre_cfg.use_complete}")
        print(f"  max_duration     = {pre_cfg.max_duration} minutes")
        print(f"  min_checklists   = {pre_cfg.min_checklists}")

    # 5) Normalization + basic filters + flyway (common to both models)
    df_norm = preprocess_ebd(df, flyway_map=flyway_map, config=pre_cfg)

    if not yu_style_filter:
        if verbose:
            print("Yu-style filtering disabled → returning normalized dataframe.")
        return df_norm

    # 6) Additional Yu-style filtering (for Yu+Kelling)
    if verbose:
        print("\nApplying Yu-style filtering on top of normalized dataframe...")

    max_hours = float(yk_cfg.get("MAX_DURATION_HOURS", 2.0))
    min_checklists = int(yk_cfg.get("MIN_CHECKLISTS", pre_cfg.min_checklists))

    df_yu = filter_and_clean_data(
        df_norm,
        min_checklists=min_checklists,
        max_duration_hours=max_hours,
        protocol_filter=None,  # set to "Traveling" if desired
        complete_checklists_only=pre_cfg.use_complete,
        verbose=verbose,
    )

    return df_yu


# ============================================================
# EBD Preprocessing for TrueSkill
# ============================================================

def preprocess_ebd(
    df: pd.DataFrame,
    flyway_map: Dict[str, str],
    config: PreprocessConfig,
) -> pd.DataFrame:
    """
    Normalize core columns, apply basic quality filters, and assign flyway.

    This function prepares a *base* dataset that is suitable for both:
      - TrueSkill (match building + residualization),
      - Yu+Kelling (after additional Yu-style filtering).

    It assumes that column names are already pythonized.

    Parameters
    ----------
    df : pd.DataFrame
        Raw eBird dataframe with pythonized column names.
    flyway_map : dict
        Mapping from state codes (e.g. 'BG-01') to flyway names.
    config : PreprocessConfig
        Preprocessing configuration (complete-only, max duration, etc.)

    Returns
    -------
    pd.DataFrame
        Normalized dataframe with at least:
        - country_code, state_code, locality_id
        - sampling_event_identifier
        - observation_date (datetime64[ns])
        - time_observations_started (str)
        - duration_minutes (float)
        - effort_distance_km (float)
        - number_observers (float)
        - all_species_reported (str)
        - protocol_name (str)
        - scientific_name (str)
        - observer_id (str)
        - category (str)
        - flyway (str)
    """
    # Detect core columns
    col_country = detect_column(df, ["country_code"])
    col_state = detect_column(df, ["state_province", "state_code"])
    col_locid = detect_column(df, ["locality_id"])
    col_sei = detect_column(df, ["sampling_event_identifier"])
    col_obsd = detect_column(df, ["observation_date"])
    col_tstart = detect_column(df, ["time_observations_started"], required=False)
    col_durmin = detect_column(df, ["duration_minutes"])
    col_distkm = detect_column(df, ["effort_distance_km"], required=False)
    col_lat = detect_column(df, ["latitude"], required=False)
    col_lon = detect_column(df, ["longitude"], required=False)
    col_nobs = detect_column(df, ["number_observers"], required=False)
    col_complete = detect_column(df, ["all_species_reported"], required=False)
    col_protocol = detect_column(df, ["observation_type", "protocol_name"], required=False)
    col_scname = detect_column(df, ["scientific_name"])
    col_observer = detect_column(df, ["observer_id"])

    # Build normalized dataframe
    n = len(df)
    out = pd.DataFrame(
        {
            "country_code": df[col_country].astype(str),
            "state_code": df[col_state].astype(str),
            "locality_id": df[col_locid].astype(str),
            "sampling_event_identifier": df[col_sei].astype(str),
            "observation_date": pd.to_datetime(df[col_obsd], errors="coerce"),
            "time_observations_started": (
                df[col_tstart].astype(str) if col_tstart else pd.Series([""] * n)
            ),
            "duration_minutes": pd.to_numeric(df[col_durmin], errors="coerce"),
            "effort_distance_km": (
                pd.to_numeric(df[col_distkm], errors="coerce")
                if col_distkm
                else pd.Series([0.0] * n)
            ),
            "number_observers": (
                pd.to_numeric(df[col_nobs], errors="coerce")
                if col_nobs
                else pd.Series([1.0] * n)
            ),
            "all_species_reported": (
                df[col_complete].astype(str) if col_complete else pd.Series(["1"] * n)
            ),
             "latitude": (
                pd.to_numeric(df[col_lat], errors="coerce")
                if col_lat
                else pd.Series([np.nan] * n, index=df.index)
            ),
            "longitude": (
                pd.to_numeric(df[col_lon], errors="coerce")
                if col_lon
                else pd.Series([np.nan] * n, index=df.index)
            ),
            "protocol_name": (
                df[col_protocol].astype(str) if col_protocol else pd.Series([""] * n)
            ),
            "scientific_name": df[col_scname].astype(str),
            "observer_id": df[col_observer].astype(str),
            "category": (
                df["category"].astype(str)
                if "category" in df.columns
                else pd.Series([""] * n)
            ),
        }
    )

    # Basic filters – these are common to both models
    if config.use_complete:
        def _is_complete(v: str) -> bool:
            s = str(v).strip().lower()
            return s in {"1", "true", "t", "y", "yes"}

        out = out[out["all_species_reported"].apply(_is_complete)]

    out = out[
        (out["duration_minutes"] > 0)
        & (out["duration_minutes"] <= config.max_duration)
    ].copy()

    # Category filter
    if config.category_scope is not None:
        scope_lc = {str(c).lower() for c in config.category_scope}
        out = out[out["category"].astype(str).str.lower().isin(scope_lc)].copy()

    # Flyway assignment
    def _flyway_for_state(s: str) -> str:
        s = str(s)
        if s in flyway_map:
            return flyway_map[s]
        if s.startswith("BG-"):
            return "unknown_BG"
        return "non_BG"

    out["flyway"] = out["state_code"].map(_flyway_for_state)

    return out.reset_index(drop=True)



# ============================================================
# EBD Preprocessing for Yu+Kelling Model
# ============================================================

def filter_and_clean_data(
    df: pd.DataFrame,
    min_checklists: int = 20,
    max_duration_hours: float = 2.0,
    protocol_filter: Optional[str] = None,
    complete_checklists_only: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Filter and clean eBird data according to Yu et al. (2014) methodology.

    Steps:
    - Remove checklists with duration_minutes <= 0 or >= max_duration_hours * 60
    - Optionally restrict to complete checklists (all_species_reported == 1)
    - Optionally restrict to a single protocol (e.g. 'Traveling')
    - Keep only observers with at least `min_checklists` checklists

    This function is designed to be run *after* `preprocess_ebd`, but can also
    operate on a raw pythonized dataframe as long as the expected columns are present.

    Parameters
    ----------
    df : pd.DataFrame
        eBird dataframe (normalized or raw with pythonized columns).
    min_checklists : int, default 20
        Minimum number of checklists per observer.
    max_duration_hours : float, default 2.0
        Maximum checklist duration in hours.
    protocol_filter : str, optional
        If provided, keep only checklists with this protocol type/name.
    complete_checklists_only : bool, default True
        If True, require complete checklists (all_species_reported == 1).
    verbose : bool, default True
        Whether to print filtering messages.

    Returns
    -------
    pd.DataFrame
        Filtered dataframe.
    """
    initial_count = len(df)
    initial_observers = df["observer_id"].nunique()

    if verbose:
        print("\n" + "=" * 60)
        print("DATA FILTERING AND CLEANING (Yu-style)")
        print("=" * 60)
        print(
            f"Initial data: {initial_count:,} observations "
            f"from {initial_observers:,} observers"
        )

    # Critical fields needed for the Yu model
    critical_fields = [
        "observer_id",
        "sampling_event_identifier",
        "duration_minutes",
        "scientific_name",
    ]

    # Convert numerical columns to proper numeric types
    numeric_columns = [
        "duration_minutes",
        "effort_distance_km",
        "number_observers",
        "all_species_reported",
        "effort_area_ha",
        "latitude",
        "longitude",
    ]

    df = df.copy()

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if verbose:
        print("Converted numerical columns to numeric types (where present).")

    # Drop rows with missing critical fields
    df = df.dropna(subset=critical_fields)
    if verbose:
        print(f"After removing missing critical values: {len(df):,} observations")

    # Duration filter
    max_duration_minutes = max_duration_hours * 60
    df = df[(df["duration_minutes"] > 0) & (df["duration_minutes"] < max_duration_minutes)]
    if verbose:
        print(
            f"After duration filter (0 < duration < {max_duration_hours} hours): "
            f"{len(df):,} observations"
        )

    # Complete checklist filter (if requested)
    if complete_checklists_only and "all_species_reported" in df.columns:
        df = df[df["all_species_reported"] == 1]
        if verbose:
            print(
                f"After complete checklist filter (all_species_reported == 1): "
                f"{len(df):,} observations"
            )

    # Protocol filter (supports both 'protocol_name' and 'protocol_name')
    protocol_col: Optional[str] = None
    if "observation_type" in df.columns:
        protocol_col = "observation_type"
    elif "protocol_name" in df.columns:
        protocol_col = "protocol_name"

    if protocol_filter and protocol_col is not None:
        df = df[df[protocol_col] == protocol_filter]
        if verbose:
            print(
                f"After protocol filter ({protocol_col} == '{protocol_filter}'): "
                f"{len(df):,} observations"
            )

    # Count checklists per observer
    checklists_per_observer = df.groupby("observer_id")["sampling_event_identifier"].nunique()
    valid_observers = checklists_per_observer[checklists_per_observer >= min_checklists].index
    df = df[df["observer_id"].isin(valid_observers)]

    if verbose:
        print(
            f"After observer filter (>= {min_checklists} checklists): "
            f"{len(df):,} observations"
        )
        print(f"Final number of observers: {df['observer_id'].nunique():,}")
        print(
            f"Final number of checklists: "
            f"{df['sampling_event_identifier'].nunique():,}"
        )
        print("=" * 60 + "\n")

    return df



# ============================================================
# Checklist Building
# ============================================================

def build_checklists(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build per-checklist table and residualize species richness with a Poisson GLM.
    
    This function:
    1. Aggregates observations to checklist level
    2. Counts species richness per checklist
    3. Fits a Poisson GLM to predict species richness from effort
    4. Computes residuals (observed - expected species)
    5. Standardizes residuals within hotspot-month groups
    
    Args:
        df: Preprocessed eBird dataframe
        
    Returns:
        Checklist-level dataframe with columns:
            SEI, observer_id, locality_id, observation_date, duration_minutes,
            effort_distance_km, number_observers, protocol_name, flyway,
            species_count, hour, date, hours, sqrt_hours, doy, doy_sin, doy_cos,
            hour_sin, hour_cos, protocol_stationary, mu_hat, resid, resid_std, month
    """
    # Copy and add SEI column
    df = df.copy()
    df["SEI"] = df["sampling_event_identifier"].astype(str)
    
    # Calculate species richness per checklist
    species_per_sei = (df[["SEI", "scientific_name"]]
                       .dropna().drop_duplicates()
                       .groupby("SEI")["scientific_name"].nunique()
                       .rename("species_count").reset_index())

    keep_cols = ["SEI", "observer_id", "locality_id", "observation_date",
                 "time_observations_started", "duration_minutes",
                 "effort_distance_km", "number_observers", "protocol_name", "flyway"]

    chk = (df[keep_cols].drop_duplicates(subset=["SEI"]).copy()
             .merge(species_per_sei, on="SEI", how="left"))

    # Time-of-day as float hour
    tt = parse_time_column(chk["time_observations_started"])
    chk["hour"] = tt.dt.hour.fillna(7).astype(float) + tt.dt.minute.fillna(0).astype(float)/60.0

    # Features
    chk["date"] = pd.to_datetime(chk["observation_date"], errors="coerce")
    chk["hours"] = chk["duration_minutes"] / 60.0
    chk["sqrt_hours"] = np.sqrt(np.clip(chk["hours"], 1e-9, None))
    chk["effort_distance_km"] = pd.to_numeric(chk["effort_distance_km"], errors="coerce").fillna(0.0)
    chk["number_observers"] = pd.to_numeric(chk["number_observers"], errors="coerce").fillna(1.0)

    chk["doy"] = chk["date"].dt.dayofyear
    chk["doy_sin"] = np.sin(2*np.pi * chk["doy"]/365.25)
    chk["doy_cos"] = np.cos(2*np.pi * chk["doy"]/365.25)
    chk["hour_sin"] = np.sin(2*np.pi * chk["hour"]/24.0)
    chk["hour_cos"] = np.cos(2*np.pi * chk["hour"]/24.0)

    pname = chk["protocol_name"].astype(str).str.lower().replace({"travelling": "traveling"})
    chk["protocol_stationary"] = pname.str.contains("stationary", na=False).astype(int)

    chk = chk.dropna(subset=["observer_id", "locality_id", "date", "species_count", "hours"]).reset_index(drop=True)

    # Poisson GLM for residualization
    feat_cols = ["hours", "sqrt_hours", "effort_distance_km", "number_observers",
                 "doy_sin", "doy_cos", "hour_sin", "hour_cos", "protocol_stationary"]

    from sklearn.linear_model import PoissonRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    glm = make_pipeline(StandardScaler(with_mean=False), PoissonRegressor(alpha=0.5, max_iter=2000, tol=1e-7))
    glm.fit(chk[feat_cols], chk["species_count"].astype(float))
    chk["mu_hat"] = glm.predict(chk[feat_cols])
    chk["resid"] = chk["species_count"] - chk["mu_hat"]

    # Standardize residuals within (hotspot, month)
    chk["month"] = chk["date"].dt.month
    resid_std = np.empty(len(chk), dtype=float)
    resid_std.fill(np.nan)
    
    for (hotspot, month), g in chk.groupby(["locality_id", "month"], sort=False):
        idx = g.index
        std = g["resid"].std(ddof=0)
        if std < 1e-12:
            # Fallback to global std
            r = (g["resid"] - g["resid"].mean()) / (chk["resid"].std(ddof=0) + 1e-12)
        else:
            r = (g["resid"] - g["resid"].mean()) / (std + 1e-12)
        resid_std[idx] = r.values
    
    chk["resid_std"] = pd.Series(resid_std, index=chk.index)
    chk["resid_std"] = chk["resid_std"].fillna(
        (chk["resid"] - chk["resid"].mean()) / (chk["resid"].std(ddof=0) + 1e-12)
    )

    return chk


# ============================================================
# Yu+Kelling Observer Data
# ============================================================

def create_observer_data(
    df: pd.DataFrame,
    verbose: bool = True
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], pd.DataFrame, List[str]]:
    """
    Create observer-level data structure for the Yu+Kelling mixture model.
    
    For each observer, we need:
    - X: Array of durations (one per checklist)
    - Y: Array of species counts (one per checklist)
    
    Args:
        df: Filtered eBird DataFrame
        verbose: Whether to print processing information
        
    Returns:
        Tuple of:
        - List of (X, Y) tuples, one per observer
        - DataFrame with checklist-level summary
        - List of observer IDs (in same order as data list)
    """
    if verbose:
        print("\n" + "="*60)
        print("CREATING OBSERVER DATA STRUCTURE")
        print("="*60)
    
    # Aggregate to checklist level
    checklist_data = df.groupby(['observer_id', 'sampling_event_identifier']).agg({
        'duration_minutes': 'first',
        'scientific_name': 'nunique'
    }).reset_index()
    
    checklist_data.columns = ['observer_id', 'checklist_id', 'duration_minutes', 'species_count']
    
    if verbose:
        print(f"Created {len(checklist_data):,} checklist records")
        print(f"Checklists per observer: min={checklist_data.groupby('observer_id').size().min()}, "
              f"max={checklist_data.groupby('observer_id').size().max()}, "
              f"mean={checklist_data.groupby('observer_id').size().mean():.1f}")
        print(f"Species per checklist: min={checklist_data['species_count'].min()}, "
              f"max={checklist_data['species_count'].max()}, "
              f"mean={checklist_data['species_count'].mean():.1f}")
    
    # Create observer-level data structure
    observer_ids = []
    observer_data = []
    
    for observer_id in checklist_data['observer_id'].unique():
        observer_checklists = checklist_data[checklist_data['observer_id'] == observer_id]
        
        X = observer_checklists['duration_minutes'].values
        Y = observer_checklists['species_count'].values
        
        observer_ids.append(observer_id)
        observer_data.append((X, Y))
    
    if verbose:
        print(f"Processed {len(observer_data)} observers")
        print("="*60 + "\n")
    
    return observer_data, checklist_data, observer_ids


# ============================================================
# Train/Validation Split
# ============================================================

def split_train_validation(
    observer_data: List[Tuple[np.ndarray, np.ndarray]],
    observer_ids: List[str],
    val_fraction: float = 0.2,
    random_state: int = 42
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], 
           List[Tuple[np.ndarray, np.ndarray]],
           List[str], 
           List[str]]:
    """
    Split observer data into training and validation sets using GroupShuffleSplit.
    
    Ensures that all checklists from the same observer stay together in either
    training or validation set to prevent data leakage.
    
    Args:
        observer_data: List of (X, Y) tuples
        observer_ids: List of observer IDs
        val_fraction: Fraction of observers for validation (default: 0.2)
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (train_data, val_data, train_ids, val_ids)
    """
    from sklearn.model_selection import GroupShuffleSplit
    
    n_observers = len(observer_data)
    
    # Create dummy arrays for GroupShuffleSplit
    dummy_X = np.arange(n_observers).reshape(-1, 1)
    dummy_y = np.zeros(n_observers)
    groups = np.arange(n_observers)
    
    splitter = GroupShuffleSplit(
        n_splits=1, 
        test_size=val_fraction, 
        random_state=random_state
    )
    
    train_indices, val_indices = next(splitter.split(dummy_X, dummy_y, groups=groups))
    
    train_data = [observer_data[i] for i in train_indices]
    val_data = [observer_data[i] for i in val_indices]
    train_ids = [observer_ids[i] for i in train_indices]
    val_ids = [observer_ids[i] for i in val_indices]
    
    print(f"\nData split using GroupShuffleSplit:")
    print(f"  - Training: {len(train_data)} observers")
    print(f"  - Validation: {len(val_data)} observers")
    print(f"  - Split ratio: {100*(1-val_fraction):.0f}/{100*val_fraction:.0f}")
    
    return train_data, val_data, train_ids, val_ids
