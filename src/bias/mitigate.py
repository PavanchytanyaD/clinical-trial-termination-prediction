"""Bias mitigation for the data-level slices (guideline section 3, part 3).

Input:
  The per-trial slice table written by bias detection: one row per trial
  with nct_id, label (1 = stopped, 0 = completed, empty = unfinished) and
  one column per slice. A multi-value slice (e.g. therapeutic_area) holds
  its groups joined by "|".

Outputs:
  compute_weights()  one weight per trial (mean 1), plus the groups that were
                     boosted and the groups too small to boost
  resample()         a weighted resample of the trials, same size as the input
  before_after()     each group's share and stopped rate before and after

Two methods, chosen in the config:
  reweight  - give each trial a weight so small groups count more; the data
              itself is unchanged and the weights go to the training step
  resample  - draw a weighted resample of the same size, so small groups
              appear more often; useful for models that cannot take weights

before_after() shows how each group's share and stopped rate change,
so we can prove the mitigation did what we wanted.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = [
    "labeled_trials",
    "split_values",
    "group_shares",
    "compute_weights",
    "effective_sample_size",
    "resample",
    "before_after",
    "overall_stopped_rate",
]

logger = logging.getLogger(__name__)

# Group name for missing values (same as src/bias/slicing.py).
UNKNOWN = "UNKNOWN"
# Joins the groups of a multi-value slice, e.g. "neoplasms|infections".
DEFAULT_SEP = "|"
# A share within 0.1% of min_share counts as reaching it (avoids rounding flags).
SHARE_TOL = 1e-3


def labeled_trials(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Keep only finished trials (label 0 or 1). Unfinished trials are censored."""
    if label_col not in df.columns:
        raise KeyError(f"label column '{label_col}' not found in slice table")
    out = df[df[label_col].notna()].copy()
    out[label_col] = out[label_col].astype(int)
    return out.reset_index(drop=True)


def split_values(series: pd.Series, sep: str = DEFAULT_SEP) -> pd.Series:
    """Turn 'a|b' into ['a', 'b']. Missing or empty values become [UNKNOWN].

    Example:
        >>> split_values(pd.Series(["neoplasms|infections", None])).tolist()
        [['neoplasms', 'infections'], ['UNKNOWN']]
    """

    def _split(value: object) -> list[str]:
        """The groups of one multi-valued cell, or [UNKNOWN] when it is empty.
        """
        if pd.isna(value) or str(value).strip() == "":
            return [UNKNOWN]
        parts = [p.strip() for p in str(value).split(sep) if p.strip()]
        return parts or [UNKNOWN]

    return series.map(_split)


def group_shares(
    df: pd.DataFrame,
    slice_col: str,
    sep: str = DEFAULT_SEP,
    weights: ArrayLike | None = None,
) -> pd.Series:
    """Share of (weighted) trials in each group of one slice.

    A trial in several groups (e.g. two therapeutic areas) counts once in
    each, so shares of a multi-value slice can add up to more than 1.
    """
    w = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
    exploded = pd.DataFrame({"group": split_values(df[slice_col], sep).values, "w": w}).explode(
        "group"
    )
    return exploded.groupby("group")["w"].sum() / w.sum()


def _boost_factor(share: pd.Series, min_share: float) -> pd.Series:
    """Weight multiplier that lifts each group from its share to min_share.

    Multiplying a group's weights by f changes its share from s to
    f*s / (f*s + (1 - s)), since everyone else keeps their weight. Setting
    that equal to m and solving for f gives f = m(1 - s) / (s(1 - m)), so
    the group lands at exactly min_share (before the weight cap).
    """
    return min_share * (1 - share) / (share * (1 - min_share))


def _validate_settings(
    df: pd.DataFrame,
    slices: list[str],
    min_share: float,
    max_weight: float,
    min_group_size: int,
) -> None:
    """Raise if compute_weights was given settings or data it cannot use."""
    if not 0 < min_share < 1:
        raise ValueError("min_share must be between 0 and 1")
    if max_weight < 1:
        raise ValueError("max_weight must be at least 1")
    if df.empty:
        raise ValueError("no finished trials to weight")
    if min_group_size < 0:
        raise ValueError("min_group_size must be 0 or more")
    for col in slices:
        if col not in df.columns:
            raise KeyError(f"slice column '{col}' not found in slice table")


def _boostable(
    shares: pd.Series,
    counts: pd.Series,
    min_share: float,
    skip_groups: tuple[str, ...],
    min_group_size: int,
) -> pd.Series:
    """Groups below min_share that are not skipped and have enough trials.

    shares and counts are one slice's group shares and trial counts per group.
    """
    tol = SHARE_TOL * min_share
    n = counts.reindex(shares.index).fillna(0)
    return shares[
        (shares < min_share - tol)
        & (~shares.index.isin(skip_groups))
        & (n >= min_group_size)
    ]


def compute_weights(
    df: pd.DataFrame,
    slices: list[str],
    min_share: float,
    max_weight: float,
    sep: str = DEFAULT_SEP,
    skip_groups: tuple[str, ...] = (UNKNOWN,),
    max_rounds: int = 20,
    min_group_size: int = 0,
) -> tuple[pd.Series, list[dict], list[dict]]:
    """Give trials in small groups a weight above 1.

    For every slice, a group with share s below min_share (m) has its trials'
    weights multiplied by m(1 - s) / (s(1 - m)), which lifts it to m. Boosting
    one slice slightly shifts the others, so this repeats until every group is
    at least m (or max_rounds is reached). A trial in several small groups of
    one slice uses its largest factor. Weights are capped at max_weight, so a
    very tiny group may stay below m, and then scaled to mean 1 so the total
    size of the data stays the same.

    Groups with fewer than min_group_size trials are not boosted: weighting a
    handful of trials up only amplifies noise. They are returned separately so
    the report can list them as "too few trials to mitigate".

    Returns the weights (same index as df), the boosted groups, and the groups
    that were too small to boost.
    """
    _validate_settings(df, slices, min_share, max_weight, min_group_size)

    tol = SHARE_TOL * min_share
    # Per slice: each trial's list of groups, and trial counts per group.
    groups = {col: split_values(df[col], sep) for col in slices}
    counts = {col: groups[col].explode().value_counts() for col in slices}

    # --- boost small groups, round by round, until nothing changes ---
    w = np.ones(len(df))

    for _ in range(max_rounds):
        changed = False
        for col in slices:
            shares = group_shares(df, col, sep, w)
            small = _boostable(shares, counts[col], min_share, skip_groups, min_group_size)
            if small.empty:
                continue
            group_factor = _boost_factor(small, min_share).to_dict()
            factor = groups[col].map(lambda gs: max(group_factor.get(g, 1.0) for g in gs))
            new_w = np.minimum(w * factor.to_numpy(dtype=float), max_weight)
            if not np.allclose(new_w, w):
                changed = True
            w = new_w
        if not changed:
            break

    w = w * len(w) / w.sum()  # mean 1; all weights were >= 1, so max stays <= max_weight
    weights = pd.Series(w, index=df.index, name="weight")

    # --- report which groups were boosted and which had too few trials ---
    boosted: list[dict] = []
    too_few: list[dict] = []
    for col in slices:
        shares = group_shares(df, col, sep)
        to_boost = _boostable(shares, counts[col], min_share, skip_groups, min_group_size)
        for group, share in to_boost.items():
            in_group = groups[col].map(lambda gs, g=group: g in gs)
            boosted.append(
                {
                    "slice": col,
                    "group": group,
                    "n_trials": int(counts[col][group]),
                    "share_before": float(share),
                    "mean_weight": float(weights[in_group].mean()),
                }
            )
        small = shares[(shares < min_share - tol) & (~shares.index.isin(skip_groups))]
        for group, share in small.items():
            n = int(counts[col].get(group, 0))
            if n < min_group_size:
                too_few.append(
                    {"slice": col, "group": group, "n_trials": n, "share": float(share)}
                )
    return weights, boosted, too_few


def effective_sample_size(weights: ArrayLike) -> float:
    """Kish effective sample size.

    Lower than n when weights are uneven (the cost of reweighting).
    """
    w = np.asarray(weights, dtype=float)
    return float(w.sum() ** 2 / (w**2).sum())


def resample(df: pd.DataFrame, weights: pd.Series, seed: int = 42) -> pd.DataFrame:
    """Weighted resample with replacement, same size as df. Same seed gives the same result."""
    return df.sample(n=len(df), replace=True, weights=weights, random_state=seed).reset_index(
        drop=True
    )


def _group_table(
    df: pd.DataFrame,
    col: str,
    label_col: str,
    sep: str,
    weights: ArrayLike | None,
) -> pd.DataFrame:
    """Per-group trial count, weighted share and weighted stopped rate for one slice."""
    w = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
    exploded = pd.DataFrame(
        {
            "group": split_values(df[col], sep).values,
            "w": w,
            "y": df[label_col].to_numpy(dtype=float),
        }
    ).explode("group")
    # Weighted stopped rate = sum(w * y) / sum(w) within each group.
    exploded["wy"] = exploded["w"] * exploded["y"]
    table = exploded.groupby("group").agg(
        n_trials=("w", "size"), w_sum=("w", "sum"), wy_sum=("wy", "sum")
    )
    table["share"] = table["w_sum"] / w.sum()
    table["stopped_rate"] = table["wy_sum"] / table["w_sum"]
    return table[["n_trials", "share", "stopped_rate"]]


def before_after(
    before: pd.DataFrame,
    after: pd.DataFrame,
    slices: list[str],
    label_col: str,
    min_share: float,
    sep: str = DEFAULT_SEP,
    after_weights: ArrayLike | None = None,
) -> pd.DataFrame:
    """Compare every group before mitigation (unweighted) and after it.

    For reweighting, pass the same data as `after` plus `after_weights`.
    For resampling, pass the resampled data as `after` and no weights.
    """
    parts = []
    for col in slices:
        b = _group_table(before, col, label_col, sep, None)
        a = _group_table(after, col, label_col, sep, after_weights)
        t = b.merge(a[["share", "stopped_rate"]], left_index=True,
                    right_index=True, how="outer",
                    suffixes=("_before", "_after"))
        t = t.reset_index()
        t.insert(0, "slice", col)
        parts.append(t)
    out = pd.concat(parts, ignore_index=True)
    out["n_trials"] = out["n_trials"].fillna(0).astype(int)
    tol = SHARE_TOL * min_share
    out["too_small_before"] = out["share_before"] < min_share - tol
    out["too_small_after"] = out["share_after"] < min_share - tol
    return out


def overall_stopped_rate(
    df: pd.DataFrame,
    label_col: str,
    weights: ArrayLike | None = None,
) -> float:
    """Weighted share of stopped trials across all finished trials."""
    w = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
    return float((w * df[label_col].to_numpy(dtype=float)).sum() / w.sum())
