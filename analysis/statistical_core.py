"""Small, dependency-light implementations of the paper's statistical safeguards."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import norm


def required_cells_for_paired_effect(
    standardized_effect: float,
    n_tests: int,
    alpha: float = 0.05,
    power: float = 0.8,
    tail_inflation: float = 1.0,
) -> int:
    """Approximate independent cells needed for one two-sided paired edge test."""
    if standardized_effect <= 0:
        raise ValueError("standardized_effect must be positive")
    if n_tests < 1:
        raise ValueError("n_tests must be positive")
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("alpha and power must be in (0, 1)")
    if tail_inflation <= 0:
        raise ValueError("tail_inflation must be positive")

    critical = norm.ppf(1.0 - alpha / (2.0 * n_tests))
    target = norm.ppf(power)
    required = ((critical + target) * tail_inflation / standardized_effect) ** 2
    return int(math.ceil(required))


def hedges_correction_one_sample(n_cells: np.ndarray) -> np.ndarray:
    """Return the small-sample correction for one-sample standardized means."""
    degrees_freedom = np.asarray(n_cells, dtype=float) - 1.0
    correction = np.full_like(degrees_freedom, np.nan, dtype=float)
    valid = degrees_freedom > 1.0
    df = degrees_freedom[valid]
    correction[valid] = np.exp(
        gammaln(df / 2.0)
        - 0.5 * np.log(df / 2.0)
        - gammaln((df - 1.0) / 2.0)
    )
    return correction


def benjamini_hochberg_qvalues(p_values: np.ndarray) -> np.ndarray:
    """Compute monotone Benjamini-Hochberg adjusted q-values."""
    values = np.asarray(p_values, dtype=float)
    if values.size == 0:
        return np.array([], dtype=float)
    if np.any(~np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("p_values must be finite and in [0, 1]")

    order = np.argsort(values)
    ranked = values[order]
    q_ranked = np.empty_like(ranked)
    running = 1.0
    for index in range(len(ranked) - 1, -1, -1):
        running = min(running, ranked[index] * len(ranked) / (index + 1))
        q_ranked[index] = running
    q_values = np.empty_like(q_ranked)
    q_values[order] = np.clip(q_ranked, 0.0, 1.0)
    return q_values


def permute_labels_within_groups(
    labels: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Permute labels while preserving every source group's label count."""
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    if labels.shape != groups.shape:
        raise ValueError("labels and groups must have the same shape")
    permuted = labels.copy()
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        permuted[indices] = rng.permutation(labels[indices])
    return permuted


def aggregate_unique_seed_edges(raw_long: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate strict/relaxed views before aggregating across seeds."""
    required = {
        "seed",
        "source",
        "target",
        "run_mode",
        "attention_mean_score",
        "causal_mean_abs_score",
        "invariance_score",
        "label_dorothea",
        "label_trrust",
    }
    missing = required.difference(raw_long.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    mode_order = raw_long["run_mode"].map({"strict": 0, "relaxed": 1}).fillna(2)
    unique_seed_edges = (
        raw_long.assign(_mode_order=mode_order)
        .sort_values(["seed", "source", "target", "_mode_order"])
        .drop_duplicates(subset=["seed", "source", "target"], keep="first")
        .drop(columns="_mode_order")
    )
    aggregated = (
        unique_seed_edges.groupby(["source", "target"], as_index=False)
        .agg(
            attention_mean_score=("attention_mean_score", "mean"),
            causal_mean_abs_score=("causal_mean_abs_score", "mean"),
            invariance_score=("invariance_score", "mean"),
            label_dorothea=("label_dorothea", "max"),
            label_trrust=("label_trrust", "max"),
            support_runs=("seed", "nunique"),
        )
        .reset_index(drop=True)
    )
    aggregated["label_union"] = (
        (aggregated["label_dorothea"] == 1) | (aggregated["label_trrust"] == 1)
    ).astype(int)
    source_counts = aggregated["source"].value_counts()
    aggregated["source_hub_degree"] = aggregated["source"].map(source_counts).astype(int)
    return aggregated


def source_matched_overlap_test(
    top_pairs: list[tuple[str, str]],
    candidate_pairs: list[tuple[str, str]],
    candidate_sources: list[str],
    reference_edges: set[tuple[str, str]],
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, float]:
    """Compare top-k overlap with a source-composition-preserving null."""
    if not top_pairs or not candidate_pairs:
        return (float("nan"),) * 5
    if len(candidate_pairs) != len(candidate_sources):
        raise ValueError("candidate_pairs and candidate_sources must have equal length")
    if permutations < 1:
        raise ValueError("permutations must be positive")

    by_source: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for pair, source in zip(candidate_pairs, candidate_sources):
        by_source[source].append(pair)

    observed = float(sum(pair in reference_edges for pair in top_pairs))
    top_counts = pd.Series([source for source, _ in top_pairs]).value_counts().to_dict()
    null = np.zeros(permutations, dtype=float)
    for index in range(permutations):
        sampled: list[tuple[str, str]] = []
        for source, requested in top_counts.items():
            options = by_source.get(source, [])
            sample_n = min(int(requested), len(options))
            if sample_n:
                choices = rng.choice(len(options), size=sample_n, replace=False)
                sampled.extend(options[int(choice)] for choice in choices)
        null[index] = float(sum(pair in reference_edges for pair in sampled))

    p_value = float((1 + np.sum(null >= observed)) / (permutations + 1))
    null_mean = float(null.mean())
    return (
        observed,
        null_mean,
        float(np.quantile(null, 0.95)),
        p_value,
        float(observed / max(null_mean, 1e-9)),
    )
