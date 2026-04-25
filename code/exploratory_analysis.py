from __future__ import annotations

from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels
from itertools import combinations


def summarize_basic_structure(datasets: Dict[str, pd.DataFrame]) -> None:
    """
    Print basic structural information for each raw eBird dataset.

    Parameters
    ----------
    datasets : dict
        Mapping from location name to raw eBird dataframe. Each dataframe is
        expected to contain at least:
        - 'observer_id'
        - 'scientific_name'
        - 'observation_date'

    Returns
    -------
    None
        Prints summary information to stdout.
    """
    for loc, df in datasets.items():
        print("\n" + "=" * 60)
        print(f"{loc}: basic info")
        print("=" * 60)

        print(f"Rows (observations): {len(df):,}")
        print(f"Unique observers: {df['observer_id'].nunique():,}")
        print(f"Unique species: {df['scientific_name'].nunique():,}")

        dates = pd.to_datetime(df["observation_date"], errors="coerce")
        print(f"Date range: {dates.min()}  →  {dates.max()}")

        # Show a few rows as a quick sanity check
        display(df.head())


def build_checklist_tables(
    datasets: Dict[str, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    """
    Aggregate raw eBird detections to checklist-level tables for each location.

    For each location, this groups by sampling event identifier (SEI) and
    computes per-checklist species richness and basic effort metadata.

    Expected columns in each raw dataframe:
        - 'sampling_event_identifier'
        - 'observer_id'
        - 'locality_id'
        - 'observation_date'
        - 'time_observations_started'
        - 'duration_minutes'
        - 'all_species_reported'
        - 'protocol_name'
        - 'scientific_name'

    Parameters
    ----------
    datasets : dict
        Mapping from location name to raw eBird dataframe.

    Returns
    -------
    dict
        Mapping from location name to checklist-level dataframe with columns:
        - 'sampling_event_identifier'
        - 'observer_id'
        - 'locality_id'
        - 'observation_date'
        - 'time_observations_started'
        - 'duration_minutes'
        - 'all_species_reported'
        - 'protocol_name'
        - 'species_count'
        - 'date' (datetime64)
        - 'hour' (int, local hour of day)
    """
    checklists: Dict[str, pd.DataFrame] = {}

    for loc, df in datasets.items():
        print("\n" + "=" * 60)
        print(f"{loc}: checklist-level aggregation")
        print("=" * 60)

        chk = (
            df.groupby(
                [
                    "sampling_event_identifier",
                    "observer_id",
                    "locality_id",
                    "observation_date",
                    "time_observations_started",
                    "duration_minutes",
                    "all_species_reported",
                    "protocol_name",
                ],
                as_index=False,
            )
            .agg(
                species_count=("scientific_name", "nunique"),
            )
        )

        chk["date"] = pd.to_datetime(chk["observation_date"], errors="coerce")
        t = pd.to_datetime(chk["time_observations_started"], errors="coerce")
        chk["hour"] = t.dt.hour

        checklists[loc] = chk

        print(f"Checklists: {len(chk):,}")
        print(f"Observers: {chk['observer_id'].nunique():,}")
        print(
            "Species richness (min/median/max): "
            f"{chk['species_count'].min()} / "
            f"{chk['species_count'].median()} / "
            f"{chk['species_count'].max()}"
        )

    return checklists


def summarize_observer_activity(
    checklists: Dict[str, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    """
    Build per-observer summary tables for each location.

    Parameters
    ----------
    checklists : dict
        Mapping from location name to checklist-level dataframe, as produced
        by `build_checklist_tables`.

    Returns
    -------
    dict
        Mapping from location name to an observer-level dataframe with columns:
        - 'observer_id'
        - 'n_checklists'
        - 'n_species'
        - 'mean_duration'
    """
    observer_summary: Dict[str, pd.DataFrame] = {}

    for loc, chk in checklists.items():
        obs_stats = (
            chk.groupby("observer_id")
            .agg(
                n_checklists=("sampling_event_identifier", "nunique"),
                n_species=("species_count", "sum"),
                mean_duration=("duration_minutes", "mean"),
            )
            .reset_index()
        )
        observer_summary[loc] = obs_stats

        print("\n" + "=" * 60)
        print(f"{loc}: observer-level summary")
        print("=" * 60)
        print(
            obs_stats.describe()[["n_checklists", "n_species", "mean_duration"]]
        )

    return observer_summary


def plot_effort_distributions(
    checklists: Dict[str, pd.DataFrame],
    location_order: Optional[List[str]] = None,
) -> None:
    """
    Plot effort-related distributions across locations:
      - Normalized histogram of checklist durations
        (proportion of checklists per bin, by location).
      - Protocol-type proportions (restricted to Traveling and Stationary).

    This function assumes that:
      - All checklists have already been filtered to be complete
        (e.g., via `all_species_reported == 1` in preprocessing),
      - Durations have already been filtered to a sensible maximum
        (e.g. <= 120 minutes) in the preprocessing pipeline.

    Parameters
    ----------
    checklists : dict
        Mapping from location name to checklist-level dataframe.
    location_order : list of str, optional
        Order in which locations appear in the plots. If None, dict keys are used.

    Returns
    -------
    None
        Displays matplotlib figures.
    """
    if location_order is None:
        location_order = list(checklists.keys())

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # --------------------------------------------------------------
    # (1) Duration distribution (normalized)
    #     → y-axis is proportion of checklists, so locations are
    #       comparable despite different sample sizes.
    # --------------------------------------------------------------
    for loc in location_order:
        chk = checklists[loc]
        durations = chk["duration_minutes"].dropna()

        sns.histplot(
            durations,
            ax=axes[0],
            kde=False,
            bins=30,
            stat="probability",  # <-- normalize within each call
            alpha=0.5,
            label=loc,
        )

    axes[0].set_xlabel("Checklist duration (minutes)")
    axes[0].set_ylabel("Proportion of checklists")
    axes[0].set_title("Checklist duration distribution by location (normalized)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # --------------------------------------------------------------
    # (2) Protocol proportions (Traveling + Stationary only)
    # --------------------------------------------------------------
    protocol_counts: List[dict] = []
    protocols_of_interest = {"Traveling", "Stationary"}

    for loc in location_order:
        chk = checklists[loc]
        if "protocol_type" in chk.columns:
            prot = chk["protocol_type"].fillna("")
        elif "protocol_name" in chk.columns:
            prot = chk["protocol_name"].fillna("")
        else:
            # No protocol information; skip this location for this panel
            continue

        counts = prot.value_counts(normalize=True)
        for p, frac in counts.items():
            if p not in protocols_of_interest:
                continue
            protocol_counts.append(
                {"location": loc, "protocol_type": p, "prop": frac}
            )

    protocol_df = pd.DataFrame(protocol_counts)

    if not protocol_df.empty:
        sns.barplot(
            data=protocol_df,
            x="location",
            y="prop",
            hue="protocol_type",
            ax=axes[1],
            order=location_order,
        )
        axes[1].set_ylim(0, 1)
        axes[1].set_ylabel("Proportion of checklists")
        axes[1].set_title("Protocols by location (Traveling & Stationary)")
        axes[1].legend(title="Protocol", bbox_to_anchor=(1.05, 1), loc="upper left")
        axes[1].grid(True, axis="y", alpha=0.3)
    else:
        axes[1].text(
            0.5,
            0.5,
            "No Traveling/Stationary protocol data available",
            ha="center",
            va="center",
            transform=axes[1].transAxes,
        )
        axes[1].set_axis_off()

    plt.tight_layout()
    plt.show()




def plot_richness_vs_effort(
    checklists: Dict[str, pd.DataFrame],
    max_duration: float = 240.0,
    location_order: Optional[List[str]] = None,
    max_points: int = 5000,
) -> None:
    """
    Plot species richness vs checklist duration for each location.

    Parameters
    ----------
    checklists : dict
        Mapping from location name to checklist-level dataframe.
    max_duration : float, optional
        Maximum duration (minutes) to display; longer checklists are excluded
        for clarity. Default is 240 minutes.
    location_order : list of str, optional
        Order in which locations are plotted. If None, dict keys are used.
    max_points : int, optional
        Maximum number of points to sample per location for the scatterplot.
        Default is 5000.

    Returns
    -------
    None
        Displays matplotlib figures.
    """
    if location_order is None:
        location_order = list(checklists.keys())

    for loc in location_order:
        chk = checklists[loc]
        subset = chk[chk["duration_minutes"] <= max_duration].copy()

        n = len(subset)
        if n == 0:
            print(f"{loc}: no checklists with duration <= {max_duration} minutes.")
            continue

        if n > max_points:
            subset = subset.sample(max_points, random_state=42)

        plt.figure(figsize=(6, 4))
        sns.scatterplot(
            data=subset,
            x="duration_minutes",
            y="species_count",
            alpha=0.3,
        )
        sns.regplot(
            data=subset,
            x="duration_minutes",
            y="species_count",
            scatter=False,
            lowess=True,
            color="red",
        )
        plt.xlabel("Duration (minutes)")
        plt.ylabel("Species richness (checklist)")
        plt.title(f"{loc}: species richness vs effort")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


def plot_observer_effort_distribution(
    observer_summary: Dict[str, pd.DataFrame],
    location_order: Optional[List[str]] = None,
) -> None:
    """
    Plot the distribution of number of checklists per observer
    across locations, on a log scale and normalized within each location.

    The y-axis shows the *proportion* of observers (per location) whose
    checklist counts fall into each bin of log(1 + n_checklists). This
    makes the shapes comparable even when locations have very different
    numbers of observers.

    Parameters
    ----------
    observer_summary : dict
        Mapping from location name to observer-level summary dataframe, as
        produced by `summarize_observer_activity`. Each dataframe must
        contain an 'n_checklists' column.
    location_order : list of str, optional
        Order in which locations are plotted. If None, dict keys are used.

    Returns
    -------
    None
        Displays a matplotlib figure.
    """
    if location_order is None:
        location_order = list(observer_summary.keys())

    plt.figure(figsize=(8, 4))
    for loc in location_order:
        obs_stats = observer_summary[loc]
        values = np.log1p(obs_stats["n_checklists"])

        sns.histplot(
            values,
            label=loc,
            kde=False,
            bins=20,
            alpha=0.5,
            stat="probability",  # <-- normalize within each location
        )

    plt.xlabel("log(1 + #checklists per observer)")
    plt.ylabel("Proportion of observers")
    plt.title("Observer effort distribution (normalized)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()



def plot_temporal_coverage(
    checklists: Dict[str, pd.DataFrame],
    location_order: Optional[List[str]] = None,
) -> None:
    """
    Plot temporal coverage per location:
      - checklists per day-of-year,
      - time-of-day histogram.

    Parameters
    ----------
    checklists : dict
        Mapping from location name to checklist-level dataframe.
    location_order : list of str, optional
        Order in which locations are plotted. If None, dict keys are used.

    Returns
    -------
    None
        Displays matplotlib figures.
    """
    if location_order is None:
        location_order = list(checklists.keys())

    for loc in location_order:
        chk = checklists[loc].copy()
        chk["date"] = pd.to_datetime(chk["date"], errors="coerce")
        chk["doy"] = chk["date"].dt.dayofyear

        # Checklists per day-of-year
        plt.figure(figsize=(8, 3))
        (
            chk.groupby("doy")["sampling_event_identifier"]
            .nunique()
            .plot()
        )
        plt.xlabel("Day of year")
        plt.ylabel("# checklists")
        plt.title(f"{loc}: temporal coverage (checklists per day)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        # Time-of-day distribution
        plt.figure(figsize=(6, 3))
        sns.histplot(chk["hour"].dropna(), bins=24, kde=False)
        plt.xlabel("Hour of day")
        plt.ylabel("Checklists")
        plt.title(f"{loc}: time-of-day distribution")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


def plot_spatial_distribution(
    datasets: Dict[str, pd.DataFrame],
    location_order: Optional[List[str]] = None,
) -> None:
    """
    Plot raw spatial distribution (longitude vs latitude) of checklists
    for each location.

    Parameters
    ----------
    datasets : dict
        Mapping from location name to raw eBird dataframe. Expected to contain
        'longitude' and 'latitude' columns.
    location_order : list of str, optional
        Order in which locations are plotted. If None, dict keys are used.

    Returns
    -------
    None
        Displays matplotlib figures.
    """
    if location_order is None:
        location_order = list(datasets.keys())

    for loc in location_order:
        df = datasets[loc]
        plt.figure(figsize=(5, 5))
        plt.scatter(
            df["longitude"],
            df["latitude"],
            s=1,
            alpha=0.2,
        )
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.title(f"{loc}: spatial distribution of checklists (raw)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


def compute_overlap_stats(
    checklists: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Compute overlap statistics needed for TrueSkill:
    how often multiple observers are present at the same locality and date.

    Parameters
    ----------
    checklists : dict
        Mapping from location name to checklist-level dataframe.

    Returns
    -------
    pd.DataFrame
        Summary table with columns:
        - 'location'
        - 'n_locality_date'
        - 'n_multi_observer'
        - 'prop_multi_observer'
    """
    rows: List[dict] = []

    for loc, chk in checklists.items():
        chk = chk.copy()
        chk["date"] = pd.to_datetime(chk["date"], errors="coerce")

        overlap = (
            chk.groupby(["locality_id", "date"])["observer_id"]
            .nunique()
            .reset_index(name="n_observers")
        )
        n_total = len(overlap)
        multi_obs = overlap[overlap["n_observers"] >= 2]
        n_multi = len(multi_obs)

        rows.append(
            {
                "location": loc,
                "n_locality_date": n_total,
                "n_multi_observer": n_multi,
                "prop_multi_observer": n_multi / n_total if n_total > 0 else np.nan,
            }
        )

    return pd.DataFrame(rows)


def build_eda_summary(
    datasets: Dict[str, pd.DataFrame],
    checklists: Dict[str, pd.DataFrame],
    observer_summary: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build a compact cross-location summary table for the report.

    Parameters
    ----------
    datasets : dict
        Mapping from location name to raw eBird dataframe.
    checklists : dict
        Mapping from location name to checklist-level dataframe.
    observer_summary : dict
        Mapping from location name to observer-level summary dataframe.

    Returns
    -------
    pd.DataFrame
        Summary table with one row per location containing:
        - 'location'
        - 'n_observations'
        - 'n_checklists'
        - 'n_observers'
        - 'n_species'
        - 'median_duration_min'
        - 'median_species_per_checklist'
        - 'median_checklists_per_observer'
        - 'prop_complete_checklists'
        - 'prop_multi_observer_days'
    """
    summary_rows: List[dict] = []

    for loc, df in datasets.items():
        chk = checklists[loc]
        obs_stats = observer_summary[loc]

        chk_tmp = chk.copy()
        chk_tmp["date"] = pd.to_datetime(chk_tmp["date"], errors="coerce")

        overlap = (
            chk_tmp.groupby(["locality_id", "date"])["observer_id"]
            .nunique()
            .reset_index(name="n_observers")
        )
        n_total = len(overlap)
        multi_obs = overlap[overlap["n_observers"] >= 2]

        summary_rows.append(
            {
                "location": loc,
                "n_observations": len(df),
                "n_checklists": len(chk),
                "n_observers": chk["observer_id"].nunique(),
                "n_species": df["scientific_name"].nunique(),
                "median_duration_min": chk["duration_minutes"].median(),
                "median_species_per_checklist": chk["species_count"].median(),
                "median_checklists_per_observer": obs_stats["n_checklists"].median(),
                "prop_complete_checklists": (
                    chk["all_species_reported"] == 1
                ).mean(),
                "prop_multi_observer_days": (
                    len(multi_obs) / n_total if n_total > 0 else np.nan
                ),
            }
        )

    return pd.DataFrame(summary_rows)


def compute_state_cooccurrence(
    df: pd.DataFrame,
    state_col: str = "state_code",
    observer_col: str = "observer_id",
    min_states: int = 2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute multi-state observer counts per state and a state co-occurrence matrix.

    A "multi-state observer" is any observer with at least `min_states` distinct
    values in `state_col`. For these observers, we:

    - Count how many such observers ever visited each state.
    - Build a symmetric co-occurrence matrix where (i, j) is the number of
      multi-state observers who have checklists in *both* state i and state j.
      The diagonal gives the number of multi-state observers in that state.

    Parameters
    ----------
    df : pd.DataFrame
        Checklist-level or observation-level dataframe containing at least
        `observer_col` and `state_col`.
    state_col : str, default "state_code"
        Column indicating the spatial unit (state/region).
    observer_col : str, default "observer_id"
        Column indicating the observer identity.
    min_states : int, default 2
        Minimum number of distinct states per observer to be considered
        a multi-state observer.

    Returns
    -------
    state_counts_df : pd.DataFrame
        Table with columns:
        - state_col (e.g., "state_code")
        - "n_multi_state_observers"
    co_df : pd.DataFrame
        Square co-occurrence matrix (states × states) with integer counts.
    """
    # Distinct states per observer
    states_per_obs = (
        df.groupby(observer_col)[state_col]
        .nunique()
        .rename("n_states")
    )

    multi_obs_ids = states_per_obs[states_per_obs >= min_states].index

    if len(multi_obs_ids) == 0:
        # No multi-state observers → return empty frames
        return (
            pd.DataFrame(columns=[state_col, "n_multi_state_observers"]),
            pd.DataFrame(),
        )

    # Collect the set of states for each multi-state observer
    obs_states = (
        df.loc[df[observer_col].isin(multi_obs_ids)]
        .groupby(observer_col)[state_col]
        .apply(lambda s: sorted(set(s.dropna())))
    )

    multi_state_sets: List[set] = []
    for states in obs_states:
        uniq = set(states)
        if len(uniq) >= min_states:
            multi_state_sets.append(uniq)

    # All states that appear in at least one multi-state observer
    all_states = sorted({s for st in multi_state_sets for s in st})

    # Count how many multi-state observers include each state
    state_counts: Dict[str, int] = {}
    for states in multi_state_sets:
        for s in states:
            state_counts[s] = state_counts.get(s, 0) + 1

    state_counts_df = (
        pd.Series(state_counts, name="n_multi_state_observers")
        .rename_axis(state_col)
        .reset_index()
        .sort_values("n_multi_state_observers", ascending=False)
    )

    # Build co-occurrence matrix
    index_map = {s: i for i, s in enumerate(all_states)}
    co_mat = np.zeros((len(all_states), len(all_states)), dtype=int)

    for states in multi_state_sets:
        states_sorted = sorted(states)
        # Off-diagonal: pairs of states visited by the same observer
        for a, b in combinations(states_sorted, 2):
            i, j = index_map[a], index_map[b]
            co_mat[i, j] += 1
            co_mat[j, i] += 1
        # Diagonal: count each observer once per state
        for a in states_sorted:
            i = index_map[a]
            co_mat[i, i] += 1

    co_df = pd.DataFrame(co_mat, index=all_states, columns=all_states)
    return state_counts_df, co_df


def plot_state_cooccurrence_heatmap(
    co_df: pd.DataFrame,
    state_counts_df: Optional[pd.DataFrame] = None,
    state_name_map: Optional[Mapping[str, str]] = None,
    state_col: str = "state_code",
    top_n: Optional[int] = 12,
    title: str = "State co-occurrence among multi-state observers",
    figsize: Tuple[float, float] = (8.0, 6.0),
    square_cells: bool = False,
) -> pd.DataFrame:
    """
    Plot a heatmap of state co-occurrence among multi-state (or multi-flyway) observers.

    Parameters
    ----------
    co_df : pd.DataFrame
        Square co-occurrence matrix produced by `compute_state_cooccurrence`.
    state_counts_df : pd.DataFrame, optional
        Output from `compute_state_cooccurrence`. If provided and `top_n`
        is not None, only the top `top_n` states by n_multi_state_observers
        will be shown.
    state_name_map : mapping, optional
        Mapping from state codes (e.g. 'BG-02') to human-readable names
        for axis labels. If None, codes are used directly.
    state_col : str, default "state_code"
        Name of the state column in `state_counts_df`.
    top_n : int or None, default 12
        Maximum number of states to display. If None, all states are shown.
    title : str, default
        Title for the plot.
    figsize : tuple of float, default (8.0, 6.0)
        Figure size (width, height).
    square_cells : bool, default False
        If True, use a square-cell heatmap (good for small matrices such as flyways).

    Returns
    -------
    pd.DataFrame
        The submatrix that was actually plotted (possibly restricted to top_n).
    """
    if co_df.empty:
        print("No co-occurrence data to plot (no multi-state observers).")
        return co_df

    if top_n is not None and state_counts_df is not None and not state_counts_df.empty:
        top_states = (
            state_counts_df.sort_values("n_multi_state_observers", ascending=False)
            .head(top_n)[state_col]
            .tolist()
        )
        co_sub = co_df.loc[top_states, top_states]
    else:
        co_sub = co_df
        top_states = list(co_df.index)

    if state_name_map is not None:
        labels = [state_name_map.get(s, s) for s in top_states]
    else:
        labels = top_states

    fig, ax = plt.subplots(figsize=figsize)

    if square_cells:
        # Use seaborn heatmap with square cells – perfect for small matrices
        sns.heatmap(
            co_sub,
            ax=ax,
            square=True,
            cbar_kws={"label": "# observers active in both areas"},
            xticklabels=labels,
            yticklabels=labels,
        )
        ax.set_xticklabels(labels, rotation=75, ha="right")
    else:
        # Fallback to imshow for larger matrices
        im = ax.imshow(
            co_sub.values,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_xticks(range(len(top_states)))
        ax.set_yticks(range(len(top_states)))
        ax.set_xticklabels(labels, rotation=75, ha="right")
        ax.set_yticklabels(labels)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("# observers active in both areas")

    ax.set_title(title)
    plt.tight_layout()
    plt.show()

    return co_sub



def plot_multi_state_observer_counts(
    state_counts_df: pd.DataFrame,
    state_name_map: Optional[Mapping[str, str]] = None,
    state_col: str = "state_code",
    title: str = "Multi-state observers per state",
    figsize: Tuple[float, float] = (10.0, 6.0),
) -> None:
    """
    Plot how many multi-state observers include each state, as a bar chart.

    Parameters
    ----------
    state_counts_df : pd.DataFrame
        Output from `compute_state_cooccurrence`, with columns:
        - state_col (e.g. "state_code")
        - "n_multi_state_observers"
    state_name_map : mapping, optional
        Mapping from state codes to human-readable names. If None, codes
        are used as labels.
    state_col : str, default "state_code"
        Name of the state column.
    title : str, default
        Plot title.
    figsize : tuple of float, default (10.0, 6.0)
        Figure size.

    Returns
    -------
    None
        Displays a matplotlib figure.
    """
    if state_counts_df.empty:
        print("No multi-state observers found; nothing to plot.")
        return

    df_plot = state_counts_df.copy()

    if state_name_map is not None:
        df_plot["state_name"] = df_plot[state_col].map(state_name_map).fillna(
            df_plot[state_col]
        )
    else:
        df_plot["state_name"] = df_plot[state_col]

    df_plot = df_plot.sort_values("n_multi_state_observers", ascending=False)

    plt.figure(figsize=figsize)
    plt.bar(df_plot["state_name"], df_plot["n_multi_state_observers"])
    plt.xticks(rotation=75, ha="right")
    plt.ylabel("Observers active in >1 state (count)")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def compute_flyway_observer_stats(
    df_bg: pd.DataFrame,
    observer_col: str = "observer_id",
    flyway_col: str = "flyway",
    min_flyways: int = 2,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compute flyway-related observer statistics for Bulgaria.

    This function returns:
      1) Unique observers per flyway (all observers).
      2) Multi-flyway observer counts per flyway (observers with >= min_flyways).
      3) A flyway co-occurrence matrix for multi-flyway observers.

    Parameters
    ----------
    df_bg : pd.DataFrame
        Preprocessed Bulgarian dataframe containing at least `observer_col`
        and `flyway_col`.
    observer_col : str, default "observer_id"
        Observer ID column.
    flyway_col : str, default "flyway"
        Flyway label column (e.g. "Via_Pontica", "Via_Aristotelis", "Via_Balcanica").
    min_flyways : int, default 2
        Minimum number of distinct flyways to be considered a multi-flyway observer.

    Returns
    -------
    unique_per_flyway : pd.DataFrame
        Columns: flyway_col, "n_unique_observers"
    flyway_multi_counts : pd.DataFrame
        Columns: flyway_col, "n_multi_state_observers"
        (n_multi_state_observers here means observers active in >= min_flyways)
    flyway_co_df : pd.DataFrame
        Flyway co-occurrence matrix (flyways × flyways).
    """
    # 1) Unique observers per flyway (regardless of single- or multi-flyway)
    unique_per_flyway = (
        df_bg.groupby(flyway_col)[observer_col]
        .nunique()
        .rename("n_unique_observers")
        .reset_index()
        .sort_values("n_unique_observers", ascending=False)
    )

    # 2 & 3) Reuse the generic co-occurrence for flyways
    flyway_multi_counts, flyway_co_df = compute_state_cooccurrence(
        df=df_bg,
        state_col=flyway_col,
        observer_col=observer_col,
        min_states=min_flyways,
    )

    return unique_per_flyway, flyway_multi_counts, flyway_co_df


def plot_unique_observers_per_flyway(
    unique_per_flyway: pd.DataFrame,
    flyway_col: str = "flyway",
    count_col: str = "n_unique_observers",
    title: str = "Unique observers per flyway (Bulgaria)",
    figsize: Tuple[float, float] = (8.0, 4.0),
) -> None:
    """
    Plot unique observer counts per flyway for Bulgaria.

    Parameters
    ----------
    unique_per_flyway : pd.DataFrame
        Output from `compute_flyway_observer_stats`, with columns:
        - flyway_col
        - count_col (default 'n_unique_observers').
    flyway_col : str, default "flyway"
        Flyway column name.
    count_col : str, default "n_unique_observers"
        Column containing unique observer counts.
    title : str, default
        Plot title.
    figsize : tuple of float, default (8.0, 4.0)
        Figure size.

    Returns
    -------
    None
        Displays a matplotlib figure.
    """
    if unique_per_flyway.empty:
        print("No flyway observer data to plot.")
        return

    df_plot = unique_per_flyway.sort_values(count_col, ascending=False)

    plt.figure(figsize=figsize)
    plt.bar(df_plot[flyway_col], df_plot[count_col])
    plt.ylabel("Unique observers")
    plt.title(title)
    plt.tight_layout()
    plt.show()

