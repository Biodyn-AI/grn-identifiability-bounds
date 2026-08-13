#!/usr/bin/env python3
"""Run follow-up analyses that close key submission gaps for subproject 26.

Follow-up block A (expanded calibration):
- Build a larger perturbation-backed edge set from multi-seed invariant-causal outputs.
- Re-estimate attention/causal/invariance effect sizes with bootstrap CIs.

Follow-up block B (dependence-aware multiple testing):
- Derive analytical sample complexity under multiple correction schemes.
- Simulate correlated edge statistics to assess detectability shifts.

Follow-up block C (non-MAR stress + biological validation):
- Quantify precision bias when label missingness depends on signal/hubness.
- Validate ranking signals across held-out reference labels.
- Add permutation-backed transfer significance checks.
- Compare transfer performance against a source-hubness baseline.
- Audit repeated-run score stability and identify estimation gaps.
- Add external perturbation-grounded validation and GO pathway enrichment audits.
"""

from __future__ import annotations

import argparse
import math
import pickle
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class CalibrationConfig:
    """Configuration for loading expanded perturbation-backed calibration edges."""

    run_name: str
    path: str
    seed: int
    run_mode: str


def normalize_symbol(symbol: str | None) -> str:
    """Normalize a gene symbol into a canonical uppercase token."""
    if symbol is None:
        return ""
    normalized = str(symbol).strip().replace(" ", "").replace("\t", "").strip(".").upper()
    if normalized.startswith("ENSG") and "." in normalized:
        normalized = normalized.split(".", 1)[0]
    return normalized


def split_aliases(value: str) -> list[str]:
    """Split alias strings encoded with comma or pipe separators."""
    if not value:
        return []
    return [item.strip() for item in value.replace("|", ",").split(",") if item and item.strip()]


def load_hgnc_alias_map(path: Path) -> dict[str, str]:
    """Load HGNC alias and previous-symbol mappings to approved symbols."""
    if not path.exists():
        return {}

    table = pd.read_csv(path, sep="\t", dtype=str)
    symbol_column = None
    for candidate in ("Approved symbol", "approved_symbol", "symbol", "hgnc_symbol"):
        if candidate in table.columns:
            symbol_column = candidate
            break
    if symbol_column is None:
        return {}

    alias_columns = [column for column in ("Alias symbols", "Previous symbols", "alias_symbol", "prev_symbol") if column in table.columns]
    mapping: dict[str, str] = {}

    for _, row in table.iterrows():
        approved = normalize_symbol(row.get(symbol_column))
        if not approved:
            continue
        if approved not in mapping:
            mapping[approved] = approved
        for alias_column in alias_columns:
            raw_aliases = row.get(alias_column)
            if not isinstance(raw_aliases, str) or not raw_aliases:
                continue
            for alias in split_aliases(raw_aliases):
                normalized_alias = normalize_symbol(alias)
                if normalized_alias and normalized_alias not in mapping:
                    mapping[normalized_alias] = approved
    return mapping


def canonical_symbol(symbol: str | None, alias_map: dict[str, str]) -> str:
    """Map gene symbol to canonical HGNC symbol when alias mapping is available."""
    normalized = normalize_symbol(symbol)
    if not normalized:
        return ""
    return alias_map.get(normalized, normalized)


def mean_expression(adata: sc.AnnData) -> np.ndarray:
    """Compute per-gene mean expression and flatten sparse/dense outputs."""
    mean = adata.X.mean(axis=0)
    if hasattr(mean, "A1"):
        return mean.A1
    return np.asarray(mean).ravel()


def parse_perturbation_source(
    raw_label: str,
    alias_map: dict[str, str],
    delimiter: str | None,
    control_labels: set[str],
    allow_multi: bool,
) -> str:
    """Parse and canonicalize perturbation source gene from a condition label."""
    raw = str(raw_label).strip()
    if not raw:
        return ""
    parts = [raw]
    if delimiter and delimiter in raw:
        parts = [part.strip() for part in raw.split(delimiter) if part and part.strip()]
    parts = [part for part in parts if part.lower() not in control_labels]
    if not parts:
        return ""
    if len(parts) > 1 and not allow_multi:
        return ""
    token = parts[0]
    if token.lower() in {"nan", "none", "na"}:
        return ""
    return canonical_symbol(token, alias_map)


def top_k_indices(values: np.ndarray, top_k: int) -> np.ndarray:
    """Return descending top-k index positions from a score vector."""
    if top_k <= 0:
        return np.array([], dtype=int)
    use_k = min(int(top_k), int(values.size))
    if use_k == 0:
        return np.array([], dtype=int)
    idx = np.argpartition(-values, use_k - 1)[:use_k]
    return idx[np.argsort(-values[idx])]


def benjamini_hochberg_qvalues(p_values: np.ndarray) -> np.ndarray:
    """Compute BH-adjusted q-values for a vector of p-values."""
    if p_values.size == 0:
        return np.array([], dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    m = float(len(ranked))
    q_ranked = np.empty_like(ranked, dtype=float)
    running = 1.0
    for idx in range(len(ranked) - 1, -1, -1):
        rank = float(idx + 1)
        value = ranked[idx] * m / rank
        running = min(running, value)
        q_ranked[idx] = running
    q_values = np.empty_like(q_ranked)
    q_values[order] = np.clip(q_ranked, 0.0, 1.0)
    return q_values


def permute_labels_within_groups(
    labels: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Permute labels while preserving every group's label count."""
    permuted = labels.copy()
    for group in np.unique(groups):
        group_idx = np.flatnonzero(groups == group)
        permuted[group_idx] = rng.permutation(labels[group_idx])
    return permuted


def enrich_go_terms(
    selected_genes: set[str],
    background_genes: set[str],
    gene_to_go: dict[str, set[str]],
    min_term_genes: int = 3,
) -> pd.DataFrame:
    """Run one-sided hypergeometric GO enrichment for selected target genes."""
    selected = sorted({gene for gene in selected_genes if gene in background_genes})
    background = sorted(background_genes)
    if not selected or not background:
        return pd.DataFrame()

    N = len(background)
    n = len(selected)
    selected_set = set(selected)

    term_to_background_genes: dict[str, set[str]] = defaultdict(set)
    for gene in background:
        for term in gene_to_go.get(gene, set()):
            term_to_background_genes[term].add(gene)

    rows: list[dict[str, float | int | str]] = []
    for term, genes_with_term in term_to_background_genes.items():
        K = len(genes_with_term)
        if K < min_term_genes:
            continue
        x = len(selected_set.intersection(genes_with_term))
        if x == 0:
            continue
        p_value = float(hypergeom.sf(x - 1, N, K, n))
        expected = (n * K) / float(N)
        fold = float(x / max(expected, 1e-12))
        rows.append(
            {
                "go_term": term,
                "selected_with_term": int(x),
                "selected_total": int(n),
                "background_with_term": int(K),
                "background_total": int(N),
                "expected_selected": float(expected),
                "fold_enrichment": fold,
                "p_value": p_value,
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["q_value_bh"] = benjamini_hochberg_qvalues(result["p_value"].to_numpy(dtype=float))
    return result.sort_values(["q_value_bh", "p_value", "fold_enrichment"], ascending=[True, True, False]).reset_index(drop=True)


def normal_quantile(probability: float) -> float:
    """Return standard-normal quantile for probability in (0, 1)."""
    if probability <= 0.0 or probability >= 1.0:
        raise ValueError(f"Probability must be in (0, 1), got {probability}.")
    return statistics.NormalDist().inv_cdf(probability)


def benjamini_hochberg_mask(p_values: np.ndarray, q_level: float) -> np.ndarray:
    """Return discovery mask selected by BH at target FDR q_level."""
    if p_values.ndim != 1:
        raise ValueError("p_values must be one-dimensional.")
    if not (0.0 < q_level < 1.0):
        raise ValueError("q_level must be in (0, 1).")

    m_tests = p_values.size
    order = np.argsort(p_values)
    ranked = p_values[order]
    thresholds = q_level * (np.arange(1, m_tests + 1) / m_tests)
    passing = np.where(ranked <= thresholds)[0]

    selected = np.zeros(m_tests, dtype=bool)
    if passing.size == 0:
        return selected

    cutoff = ranked[passing.max()]
    selected[p_values <= cutoff] = True
    return selected


def z_to_two_sided_p_values(z_scores: np.ndarray) -> np.ndarray:
    """Convert z-scores to two-sided p-values using NormalDist CDF."""
    normal = statistics.NormalDist()
    abs_z = np.abs(z_scores)
    return np.array([2.0 * (1.0 - normal.cdf(float(x))) for x in abs_z], dtype=float)


def cohen_d(pos: np.ndarray, neg: np.ndarray) -> float:
    """Compute standardized mean difference for two groups."""
    if pos.size < 2 or neg.size < 2:
        raise ValueError("Need at least two samples in each group.")

    pooled = math.sqrt((float(np.var(pos, ddof=1)) + float(np.var(neg, ddof=1))) / 2.0)
    if pooled <= 0.0:
        raise ValueError("Pooled variance is zero.")
    return float((pos.mean() - neg.mean()) / pooled)


def bootstrap_cohen_d(
    pos: np.ndarray,
    neg: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
) -> tuple[float, float]:
    """Return 95% bootstrap interval for Cohen's d."""
    draws: list[float] = []
    for _ in range(n_boot):
        pos_b = rng.choice(pos, size=pos.size, replace=True)
        neg_b = rng.choice(neg, size=neg.size, replace=True)
        try:
            draws.append(cohen_d(pos_b, neg_b))
        except ValueError:
            continue

    if not draws:
        return float("nan"), float("nan")

    low, high = np.quantile(np.array(draws), [0.025, 0.975])
    return float(low), float(high)


def bootstrap_cohen_d_by_source(
    table: pd.DataFrame,
    label_column: str,
    score_column: str,
    rng: np.random.Generator,
    n_boot: int,
) -> tuple[float, float]:
    """Bootstrap Cohen's d while preserving dependence among edges from one source."""
    grouped = [
        (
            group[label_column].to_numpy(dtype=int),
            group[score_column].to_numpy(dtype=float),
        )
        for _, group in table.groupby("source", sort=False)
    ]
    draws: list[float] = []
    for _ in range(n_boot):
        sampled_idx = rng.integers(0, len(grouped), size=len(grouped))
        labels = np.concatenate([grouped[idx][0] for idx in sampled_idx])
        scores = np.concatenate([grouped[idx][1] for idx in sampled_idx])
        pos = scores[labels == 1]
        neg = scores[labels == 0]
        if pos.size < 2 or neg.size < 2:
            continue
        try:
            draws.append(cohen_d(pos, neg))
        except ValueError:
            continue
    if not draws:
        return float("nan"), float("nan")
    low, high = np.quantile(np.asarray(draws, dtype=float), [0.025, 0.975])
    return float(low), float(high)


def aggregate_unique_seed_edges(raw_long: pd.DataFrame) -> pd.DataFrame:
    """Aggregate scores after removing strict/relaxed duplicates within seed.

    Strict and relaxed tables are two filters over the same underlying causal
    run. When an edge appears in both, its strict row is retained once so that
    it does not receive twice the weight of a relaxed-only edge.
    """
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


def load_expanded_edge_scores(repo_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and aggregate multi-run perturbation-backed edge score artifacts.

    Returns:
    - raw_long: concatenated rows from each run
    - aggregated: one row per (source, target) with mean scores and labels
    """
    configs = [
        CalibrationConfig(
            run_name="seed42_results",
            path="single_cell_mechinterp/outputs/invariant_causal_edges/results/edge_scores.tsv",
            seed=42,
            run_mode="strict",
        ),
        CalibrationConfig(
            run_name="seed42_results_min_cells1",
            path="single_cell_mechinterp/outputs/invariant_causal_edges/results_min_cells1/edge_scores.tsv",
            seed=42,
            run_mode="relaxed",
        ),
        CalibrationConfig(
            run_name="seed43_results",
            path="single_cell_mechinterp/outputs/invariant_causal_edges/multiseed/seed_43/results/edge_scores.tsv",
            seed=43,
            run_mode="strict",
        ),
        CalibrationConfig(
            run_name="seed43_results_min_cells1",
            path="single_cell_mechinterp/outputs/invariant_causal_edges/multiseed/seed_43/results_min_cells1/edge_scores.tsv",
            seed=43,
            run_mode="relaxed",
        ),
        CalibrationConfig(
            run_name="seed44_results",
            path="single_cell_mechinterp/outputs/invariant_causal_edges/multiseed/seed_44/results/edge_scores.tsv",
            seed=44,
            run_mode="strict",
        ),
        CalibrationConfig(
            run_name="seed44_results_min_cells1",
            path="single_cell_mechinterp/outputs/invariant_causal_edges/multiseed/seed_44/results_min_cells1/edge_scores.tsv",
            seed=44,
            run_mode="relaxed",
        ),
        CalibrationConfig(
            run_name="seed46_results",
            path="single_cell_mechinterp/outputs/invariant_causal_edges/multiseed/seed_46/results/edge_scores.tsv",
            seed=46,
            run_mode="strict",
        ),
        CalibrationConfig(
            run_name="seed46_results_min_cells1",
            path="single_cell_mechinterp/outputs/invariant_causal_edges/multiseed/seed_46/results_min_cells1/edge_scores.tsv",
            seed=46,
            run_mode="relaxed",
        ),
        CalibrationConfig(
            run_name="seed146_results",
            path="single_cell_mechinterp/outputs/invariant_causal_edges/multiseed/seed_146/results/edge_scores.tsv",
            seed=146,
            run_mode="strict",
        ),
        CalibrationConfig(
            run_name="seed146_results_min_cells1",
            path="single_cell_mechinterp/outputs/invariant_causal_edges/multiseed/seed_146/results_min_cells1/edge_scores.tsv",
            seed=146,
            run_mode="relaxed",
        ),
    ]

    required_columns = [
        "source",
        "target",
        "attention_mean_score",
        "causal_mean_abs_score",
        "invariance_score",
        "label_dorothea",
        "label_trrust",
    ]

    frames: list[pd.DataFrame] = []
    for config in configs:
        path = repo_root / config.path
        if not path.exists():
            continue
        frame = pd.read_csv(path, sep="\t")
        missing = [column for column in required_columns if column not in frame.columns]
        if missing:
            raise RuntimeError(f"Missing columns in {path}: {missing}")
        frame = frame[required_columns].copy()
        frame["run_name"] = config.run_name
        frame["seed"] = int(config.seed)
        frame["run_mode"] = config.run_mode
        frame["source_path"] = config.path
        frames.append(frame)

    if not frames:
        raise RuntimeError("No expanded edge score files found.")

    raw_long = pd.concat(frames, ignore_index=True)
    aggregated = aggregate_unique_seed_edges(raw_long)

    return raw_long, aggregated


def calibrate_from_table(
    table: pd.DataFrame,
    seed: int,
    bootstrap: int,
    label_suffix: str,
) -> pd.DataFrame:
    """Compute effect-size calibration metrics from an edge-score table."""
    rng = np.random.default_rng(seed)
    score_columns = {
        "attention": "attention_mean_score",
        "causal": "causal_mean_abs_score",
        "invariance": "invariance_score",
    }
    label_columns = {
        "dorothea": "label_dorothea",
        "trrust": "label_trrust",
        "union": "label_union",
    }

    rows: list[dict[str, float | int | str]] = []
    for label_name, label_column in label_columns.items():
        for score_name, score_column in score_columns.items():
            pos = table.loc[table[label_column] == 1, score_column].to_numpy(dtype=float)
            neg = table.loc[table[label_column] == 0, score_column].to_numpy(dtype=float)
            if pos.size < 2 or neg.size < 2:
                continue
            d_value = cohen_d(pos, neg)
            ci_low, ci_high = bootstrap_cohen_d(pos, neg, rng=rng, n_boot=bootstrap)
            cluster_ci_low, cluster_ci_high = bootstrap_cohen_d_by_source(
                table=table,
                label_column=label_column,
                score_column=score_column,
                rng=rng,
                n_boot=bootstrap,
            )
            rows.append(
                {
                    "calibration_set": label_suffix,
                    "label_set": label_name,
                    "score_type": score_name,
                    "score_column": score_column,
                    "n_pos": int(pos.size),
                    "n_neg": int(neg.size),
                    "mean_pos": float(pos.mean()),
                    "mean_neg": float(neg.mean()),
                    "cohen_d": d_value,
                    "abs_cohen_d": abs(d_value),
                    "cohen_d_ci_low": ci_low,
                    "cohen_d_ci_high": ci_high,
                    "cohen_d_source_cluster_ci_low": cluster_ci_low,
                    "cohen_d_source_cluster_ci_high": cluster_ci_high,
                    "n_source_clusters": int(table["source"].nunique()),
                }
            )

    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError(f"Calibration table {label_suffix} produced no rows.")
    return result.sort_values(["label_set", "score_type"]).reset_index(drop=True)


def harmonic_number(n: int) -> float:
    """Approximate harmonic number H_n accurately for large n."""
    if n < 1:
        raise ValueError("n must be >= 1")
    # Use exact sum for moderate n and asymptotic expansion for very large n.
    if n <= 5_000_000:
        return float(np.sum(1.0 / np.arange(1, n + 1)))
    gamma = 0.5772156649015329
    return math.log(n) + gamma + 1.0 / (2.0 * n) - 1.0 / (12.0 * n * n)


def effective_tests_participation_ratio(m_tests: int, rho: float) -> float:
    """Return participation-ratio effective tests under equicorrelation rho."""
    if m_tests < 1:
        raise ValueError("m_tests must be >=1")
    if not (0.0 <= rho < 1.0):
        raise ValueError("rho must be in [0,1).")
    lambda1 = 1.0 + (m_tests - 1.0) * rho
    lambda_rest = 1.0 - rho
    denom = lambda1**2 + (m_tests - 1.0) * (lambda_rest**2)
    m_eff = (m_tests**2) / denom
    return float(max(1.0, min(float(m_tests), m_eff)))


def effective_tests_li_ji(m_tests: int, rho: float) -> float:
    """Simple Li-Ji style effective test approximation for equicorrelation."""
    if not (0.0 <= rho <= 1.0):
        raise ValueError("rho must be in [0,1].")
    m_eff = 1.0 + (m_tests - 1.0) * (1.0 - rho)
    return float(max(1.0, min(float(m_tests), m_eff)))


def sample_complexity_from_alpha_eff(
    effect_size: float,
    alpha_eff: float,
    power: float,
    tail_inflation: float,
) -> int:
    """Return required n for two-sided z-style testing with direct alpha_eff input."""
    if effect_size <= 0.0:
        raise ValueError("effect_size must be positive.")
    if not (0.0 < alpha_eff < 1.0):
        raise ValueError("alpha_eff must be in (0,1).")
    z_alpha = normal_quantile(1.0 - alpha_eff / 2.0)
    z_power = normal_quantile(power)
    required_n = ((z_alpha + z_power) * tail_inflation / effect_size) ** 2
    return int(math.ceil(required_n))


def build_dependence_adjusted_bounds(
    effect_sizes: dict[str, float],
    m_tests_list: list[int],
    rho_values: list[float],
    alpha: float,
    power: float,
) -> pd.DataFrame:
    """Compute dependence-aware sample complexity under several corrections."""
    rows: list[dict[str, float | int | str]] = []

    for m_tests in m_tests_list:
        h_m = harmonic_number(m_tests)
        for rho in rho_values:
            m_eff_pr = effective_tests_participation_ratio(m_tests, rho)
            m_eff_lj = effective_tests_li_ji(m_tests, rho)

            alpha_eff_values = {
                "bonferroni": alpha / m_tests,
                "sidak": 1.0 - (1.0 - alpha) ** (1.0 / m_tests),
                "by": alpha / (m_tests * h_m),
                "effective_m_pr": alpha / m_eff_pr,
                "effective_m_lj": alpha / m_eff_lj,
            }

            for signal_family, effect_size in effect_sizes.items():
                for correction, alpha_eff in alpha_eff_values.items():
                    rows.append(
                        {
                            "signal_family": signal_family,
                            "m_tests": int(m_tests),
                            "rho": float(rho),
                            "correction": correction,
                            "alpha_eff": float(alpha_eff),
                            "required_n": sample_complexity_from_alpha_eff(
                                effect_size=effect_size,
                                alpha_eff=alpha_eff,
                                power=power,
                                tail_inflation=1.0,
                            ),
                            "m_eff_participation": float(m_eff_pr),
                            "m_eff_li_ji": float(m_eff_lj),
                        }
                    )

    return pd.DataFrame(rows).sort_values(
        ["signal_family", "m_tests", "rho", "correction"]
    ).reset_index(drop=True)


def simulate_correlated_replicate(
    rng: np.random.Generator,
    n_tests: int,
    n_cells: int,
    true_edge_rate: float,
    effect_size: float,
    q_level: float,
    rho: float,
    tail_inflation: float,
) -> tuple[float, float]:
    """Simulate one replicate with equicorrelated z-statistics."""
    if not (0.0 <= rho < 1.0):
        raise ValueError("rho must be in [0,1).")

    true_mask = rng.random(n_tests) < true_edge_rate
    edge_sign = rng.choice([-1.0, 1.0], size=n_tests)
    signal_shift = effect_size * math.sqrt(n_cells) / tail_inflation

    common = rng.normal(loc=0.0, scale=1.0)
    eps = rng.normal(loc=0.0, scale=1.0, size=n_tests)
    z_scores = math.sqrt(rho) * common + math.sqrt(1.0 - rho) * eps
    z_scores[true_mask] += edge_sign[true_mask] * signal_shift

    p_values = z_to_two_sided_p_values(z_scores)
    discoveries = benjamini_hochberg_mask(p_values, q_level=q_level)

    selected = int(discoveries.sum())
    positives = int(true_mask.sum())
    true_positives = int(np.logical_and(discoveries, true_mask).sum())
    false_positives = selected - true_positives

    tpr = 0.0 if positives == 0 else true_positives / positives
    fdr = 0.0 if selected == 0 else false_positives / selected
    return tpr, fdr


def run_dependence_simulation_grid(
    effect_sizes: dict[str, float],
    n_tests: int,
    true_edge_rate: float,
    q_level: float,
    rho_values: list[float],
    n_cells_grid: list[int],
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    """Simulate detectability under correlated test statistics."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []

    for signal_family, effect_size in effect_sizes.items():
        for rho in rho_values:
            for n_cells in n_cells_grid:
                tpr_values: list[float] = []
                fdr_values: list[float] = []
                for _ in range(replicates):
                    tpr, fdr = simulate_correlated_replicate(
                        rng=rng,
                        n_tests=n_tests,
                        n_cells=n_cells,
                        true_edge_rate=true_edge_rate,
                        effect_size=effect_size,
                        q_level=q_level,
                        rho=rho,
                        tail_inflation=1.0,
                    )
                    tpr_values.append(tpr)
                    fdr_values.append(fdr)

                rows.append(
                    {
                        "signal_family": signal_family,
                        "rho": rho,
                        "n_cells": n_cells,
                        "tpr_mean": float(np.mean(tpr_values)),
                        "tpr_p05": float(np.quantile(tpr_values, 0.05)),
                        "tpr_p95": float(np.quantile(tpr_values, 0.95)),
                        "fdr_mean": float(np.mean(fdr_values)),
                        "fdr_p05": float(np.quantile(fdr_values, 0.05)),
                        "fdr_p95": float(np.quantile(fdr_values, 0.95)),
                    }
                )

    summary = pd.DataFrame(rows).sort_values(["signal_family", "rho", "n_cells"]).reset_index(
        drop=True
    )
    return summary


def logistic(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def scale_probs_to_target_mean(weights: np.ndarray, target_mean: float) -> np.ndarray:
    """Scale nonnegative weights into probabilities with specified mean.

    We solve mean(min(1, c * w)) = target_mean via bisection on c.
    """
    if target_mean <= 0.0 or target_mean > 1.0:
        raise ValueError("target_mean must be in (0,1].")
    if weights.ndim != 1:
        raise ValueError("weights must be 1D.")

    w = np.maximum(weights.astype(float), 1e-12)
    low, high = 0.0, 1.0
    # Expand upper bound until mean constraint is reachable.
    while np.minimum(1.0, high * w).mean() < target_mean and high < 1e9:
        high *= 2.0

    for _ in range(80):
        mid = 0.5 * (low + high)
        mean_mid = np.minimum(1.0, mid * w).mean()
        if mean_mid >= target_mean:
            high = mid
        else:
            low = mid

    return np.minimum(1.0, high * w)


def run_non_mar_stress(
    edges: pd.DataFrame,
    score_columns: dict[str, str],
    coverages: list[float],
    topk_values: list[int],
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    """Quantify observed-precision bias under several missingness mechanisms."""
    rng = np.random.default_rng(seed)

    y_true = edges["label_union"].to_numpy(dtype=int)
    pos_mask = y_true == 1

    source_degree = edges["source_hub_degree"].to_numpy(dtype=float)
    source_degree_norm = (source_degree - source_degree.mean()) / (source_degree.std() + 1e-9)

    rows: list[dict[str, float | int | str]] = []
    for score_name, score_column in score_columns.items():
        score = edges[score_column].to_numpy(dtype=float)
        score_z = (score - score.mean()) / (score.std() + 1e-9)

        # Missingness weighting functions over positive edges only.
        mechanism_weights = {
            "mar": np.ones(pos_mask.sum(), dtype=float),
            "mnar_easy_score": logistic(score_z[pos_mask]),
            "mnar_hard_score": logistic(-score_z[pos_mask]),
            "mnar_hub_source": logistic(source_degree_norm[pos_mask]),
        }

        ranked_indices = np.argsort(-score)

        for mechanism, pos_weights in mechanism_weights.items():
            for coverage in coverages:
                probs_pos = scale_probs_to_target_mean(pos_weights, target_mean=coverage)

                for top_k in topk_values:
                    if top_k > len(edges):
                        continue

                    true_precision = float(y_true[ranked_indices[:top_k]].mean())
                    bias_values: list[float] = []
                    observed_precision_values: list[float] = []

                    for _ in range(replicates):
                        observed_label = np.zeros(len(edges), dtype=int)
                        pos_indices = np.where(pos_mask)[0]
                        draw = rng.random(pos_indices.size)
                        observed_positive = draw < probs_pos
                        observed_label[pos_indices] = observed_positive.astype(int)

                        observed_precision = float(observed_label[ranked_indices[:top_k]].mean())
                        observed_precision_values.append(observed_precision)
                        bias_values.append(observed_precision - true_precision)

                    rows.append(
                        {
                            "score_family": score_name,
                            "mechanism": mechanism,
                            "coverage": coverage,
                            "top_k": top_k,
                            "true_precision": true_precision,
                            "observed_precision_mean": float(np.mean(observed_precision_values)),
                            "observed_precision_p05": float(np.quantile(observed_precision_values, 0.05)),
                            "observed_precision_p95": float(np.quantile(observed_precision_values, 0.95)),
                            "precision_bias_mean": float(np.mean(bias_values)),
                            "precision_bias_p05": float(np.quantile(bias_values, 0.05)),
                            "precision_bias_p95": float(np.quantile(bias_values, 0.95)),
                        }
                    )

    return pd.DataFrame(rows).sort_values(
        ["score_family", "mechanism", "coverage", "top_k"]
    ).reset_index(drop=True)


def compute_cross_reference_validation(
    edges: pd.DataFrame,
    score_columns: dict[str, str],
    top_k_values: list[int],
) -> pd.DataFrame:
    """Evaluate ranking against held-out reference labels for plausibility checks."""
    rows: list[dict[str, float | int | str]] = []

    tasks = [
        {
            "task": "predict_trrust_given_not_dorothea",
            "subset_mask": edges["label_dorothea"] == 0,
            "target_label": "label_trrust",
        },
        {
            "task": "predict_dorothea_given_not_trrust",
            "subset_mask": edges["label_trrust"] == 0,
            "target_label": "label_dorothea",
        },
    ]

    for task in tasks:
        subset = edges.loc[task["subset_mask"]].copy()
        y = subset[task["target_label"]].to_numpy(dtype=int)
        positives = int(y.sum())
        negatives = int((y == 0).sum())
        if positives < 2 or negatives < 2:
            continue

        for score_name, score_column in score_columns.items():
            score = subset[score_column].to_numpy(dtype=float)
            aupr = float(average_precision_score(y, score))
            auroc = float(roc_auc_score(y, score))

            ranked = subset.assign(score=score).sort_values("score", ascending=False)
            for top_k in top_k_values:
                if top_k > len(ranked):
                    continue
                precision_at_k = float(ranked.iloc[:top_k][task["target_label"]].mean())
                rows.append(
                    {
                        "task": task["task"],
                        "score_family": score_name,
                        "n_edges": int(len(subset)),
                        "n_pos": positives,
                        "n_neg": negatives,
                        "aupr": aupr,
                        "auroc": auroc,
                        "top_k": top_k,
                        "precision_at_k": precision_at_k,
                    }
                )

    return pd.DataFrame(rows).sort_values(["task", "score_family", "top_k"]).reset_index(
        drop=True
    )


def compute_cross_reference_hub_baseline(
    edges: pd.DataFrame,
    score_columns: dict[str, str],
) -> pd.DataFrame:
    """Compare score-family transfer metrics against a source-hubness baseline."""
    rows: list[dict[str, float | int | str]] = []
    predictor_columns = dict(score_columns)
    predictor_columns["hub_source"] = "source_hub_degree"

    tasks = [
        {
            "task": "predict_trrust_given_not_dorothea",
            "subset_mask": edges["label_dorothea"] == 0,
            "target_label": "label_trrust",
        },
        {
            "task": "predict_dorothea_given_not_trrust",
            "subset_mask": edges["label_trrust"] == 0,
            "target_label": "label_dorothea",
        },
    ]

    for task in tasks:
        subset = edges.loc[task["subset_mask"]].copy()
        y = subset[task["target_label"]].to_numpy(dtype=int)
        positives = int(y.sum())
        negatives = int((y == 0).sum())
        if positives < 2 or negatives < 2:
            continue

        for predictor_name, predictor_column in predictor_columns.items():
            values = subset[predictor_column].to_numpy(dtype=float)
            rows.append(
                {
                    "task": task["task"],
                    "predictor": predictor_name,
                    "n_edges": int(len(subset)),
                    "n_pos": positives,
                    "n_neg": negatives,
                    "aupr": float(average_precision_score(y, values)),
                    "auroc": float(roc_auc_score(y, values)),
                }
            )

    result = pd.DataFrame(rows).sort_values(["task", "predictor"]).reset_index(drop=True)
    if result.empty:
        return result

    hub = result[result["predictor"] == "hub_source"][
        ["task", "aupr", "auroc"]
    ].rename(columns={"aupr": "hub_aupr", "auroc": "hub_auroc"})
    result = result.merge(hub, on="task", how="left")
    result["delta_aupr_vs_hub"] = result["aupr"] - result["hub_aupr"]
    result["delta_auroc_vs_hub"] = result["auroc"] - result["hub_auroc"]
    return result


def compute_cross_reference_permutation_validation(
    edges: pd.DataFrame,
    score_columns: dict[str, str],
    permutations: int,
    seed: int,
) -> pd.DataFrame:
    """Evaluate transfer metrics against source-stratified label permutations.

    Reference membership is strongly source-dependent. Global permutation can
    therefore mistake source hubness for edge-level ranking signal.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []

    tasks = [
        {
            "task": "predict_trrust_given_not_dorothea",
            "subset_mask": edges["label_dorothea"] == 0,
            "target_label": "label_trrust",
        },
        {
            "task": "predict_dorothea_given_not_trrust",
            "subset_mask": edges["label_trrust"] == 0,
            "target_label": "label_dorothea",
        },
    ]

    for task in tasks:
        subset = edges.loc[task["subset_mask"]].copy()
        y = subset[task["target_label"]].to_numpy(dtype=int)
        groups = subset["source"].astype(str).to_numpy()
        positives = int(y.sum())
        negatives = int((y == 0).sum())
        if positives < 2 or negatives < 2:
            continue

        for score_name, score_column in score_columns.items():
            score = subset[score_column].to_numpy(dtype=float)
            obs_aupr = float(average_precision_score(y, score))
            obs_auroc = float(roc_auc_score(y, score))

            perm_aupr: list[float] = []
            perm_auroc: list[float] = []
            for _ in range(permutations):
                y_perm = y.copy()
                for source in np.unique(groups):
                    source_idx = np.flatnonzero(groups == source)
                    y_perm[source_idx] = rng.permutation(y[source_idx])
                perm_aupr.append(float(average_precision_score(y_perm, score)))
                perm_auroc.append(float(roc_auc_score(y_perm, score)))

            perm_aupr_arr = np.array(perm_aupr, dtype=float)
            perm_auroc_arr = np.array(perm_auroc, dtype=float)
            aupr_p = float((1 + np.sum(perm_aupr_arr >= obs_aupr)) / (permutations + 1))
            auroc_p = float((1 + np.sum(perm_auroc_arr >= obs_auroc)) / (permutations + 1))

            rows.append(
                {
                    "task": task["task"],
                    "score_family": score_name,
                    "n_edges": int(len(subset)),
                    "n_pos": positives,
                    "obs_aupr": obs_aupr,
                    "obs_auroc": obs_auroc,
                    "perm_aupr_mean": float(np.mean(perm_aupr_arr)),
                    "perm_aupr_p95": float(np.quantile(perm_aupr_arr, 0.95)),
                    "perm_aupr_p_value": aupr_p,
                    "perm_auroc_mean": float(np.mean(perm_auroc_arr)),
                    "perm_auroc_p95": float(np.quantile(perm_auroc_arr, 0.95)),
                    "perm_auroc_p_value": auroc_p,
                }
            )

    result = pd.DataFrame(rows).sort_values(["task", "score_family"]).reset_index(drop=True)
    if result.empty:
        return result
    result["perm_aupr_q_value_bh"] = benjamini_hochberg_qvalues(
        result["perm_aupr_p_value"].to_numpy(dtype=float)
    )
    result["perm_auroc_q_value_bh"] = benjamini_hochberg_qvalues(
        result["perm_auroc_p_value"].to_numpy(dtype=float)
    )
    return result


def safe_aupr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute AUPR safely when class labels are degenerate."""
    if y_true.size == 0:
        return float("nan")
    positives = int(y_true.sum())
    if positives == 0 or positives == int(y_true.size):
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute AUROC safely when class labels are degenerate."""
    if y_true.size == 0:
        return float("nan")
    positives = int(y_true.sum())
    if positives == 0 or positives == int(y_true.size):
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def build_perturbation_reference_edges(
    dataset_path: Path,
    obs_key: str,
    control_labels: set[str],
    delimiter: str | None,
    allow_multi: bool,
    top_k_targets: int,
    min_cells: int,
    alias_map: dict[str, str],
) -> tuple[set[tuple[str, str]], set[str], dict[str, float | int | str]]:
    """Construct perturbation-derived source-target edges from expression shifts."""
    adata = sc.read_h5ad(dataset_path, backed="r")
    try:
        if obs_key not in adata.obs:
            raise ValueError(f"Missing obs key '{obs_key}' in {dataset_path}")

        obs_values = adata.obs[obs_key].astype(str)
        control_mask = obs_values.str.lower().isin(control_labels)
        n_control = int(control_mask.sum())
        if n_control == 0:
            raise ValueError(f"No control cells in {dataset_path} using labels={sorted(control_labels)}")

        normalized_genes = [canonical_symbol(gene, alias_map) for gene in adata.var_names]
        gene_to_index: dict[str, int] = {}
        for idx, gene in enumerate(normalized_genes):
            if gene and gene not in gene_to_index:
                gene_to_index[gene] = idx

        control_mean = mean_expression(adata[control_mask])
        unique_conditions = sorted(obs_values.unique())

        edge_set: set[tuple[str, str]] = set()
        source_set: set[str] = set()
        used_conditions = 0
        usable_cells = 0

        for raw_condition in unique_conditions:
            raw_condition_lower = str(raw_condition).lower()
            if raw_condition_lower in control_labels or raw_condition_lower in {"nan", "none", "na", ""}:
                continue
            source = parse_perturbation_source(
                raw_label=str(raw_condition),
                alias_map=alias_map,
                delimiter=delimiter,
                control_labels=control_labels,
                allow_multi=allow_multi,
            )
            if not source:
                continue

            condition_mask = obs_values == str(raw_condition)
            n_cells = int(condition_mask.sum())
            if n_cells < min_cells:
                continue

            perturb_mean = mean_expression(adata[condition_mask])
            delta = perturb_mean - control_mean
            score = np.abs(delta)
            if source in gene_to_index:
                score[gene_to_index[source]] = -np.inf
            top_idx = top_k_indices(score, top_k_targets)
            if top_idx.size == 0:
                continue

            used_conditions += 1
            usable_cells += n_cells
            source_set.add(source)
            for idx in top_idx:
                target = normalized_genes[int(idx)]
                if target:
                    edge_set.add((source, target))

        summary = {
            "n_cells": int(adata.n_obs),
            "n_genes": int(adata.n_vars),
            "n_control_cells": n_control,
            "n_unique_conditions": int(len(unique_conditions)),
            "n_used_conditions": int(used_conditions),
            "n_cells_in_used_conditions": int(usable_cells),
            "n_reference_sources": int(len(source_set)),
            "n_reference_edges": int(len(edge_set)),
            "top_k_targets": int(top_k_targets),
            "min_cells": int(min_cells),
        }
        return edge_set, source_set, summary
    finally:
        if getattr(adata, "isbacked", False):
            adata.file.close()


def source_matched_overlap_test(
    top_pairs: list[tuple[str, str]],
    candidate_pairs: list[tuple[str, str]],
    candidate_sources: list[str],
    reference_edges: set[tuple[str, str]],
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, float]:
    """Run source-matched randomization test for top-k overlap."""
    if not top_pairs or not candidate_pairs:
        return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")

    by_source: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for pair, source in zip(candidate_pairs, candidate_sources):
        by_source[source].append(pair)

    observed_overlap = float(sum(1 for pair in top_pairs if pair in reference_edges))
    null_overlaps = np.zeros(permutations, dtype=float)
    top_counts = pd.Series([source for source, _ in top_pairs]).value_counts().to_dict()

    for idx in range(permutations):
        sampled_pairs: list[tuple[str, str]] = []
        for source, requested_n in top_counts.items():
            options = by_source.get(source, [])
            if not options:
                continue
            sample_n = min(int(requested_n), len(options))
            sampled_idx = rng.choice(len(options), size=sample_n, replace=False)
            sampled_pairs.extend(options[int(option_idx)] for option_idx in sampled_idx)
        null_overlaps[idx] = float(sum(1 for pair in sampled_pairs if pair in reference_edges))

    p_value = float((1 + np.sum(null_overlaps >= observed_overlap)) / (permutations + 1))
    null_mean = float(null_overlaps.mean())
    null_p95 = float(np.quantile(null_overlaps, 0.95))
    fold = float(observed_overlap / max(null_mean, 1e-9))
    return observed_overlap, null_mean, null_p95, p_value, fold


def compute_perturbation_biological_validation(
    repo_root: Path,
    edges: pd.DataFrame,
    score_columns: dict[str, str],
    permutations: int,
    seed: int,
    top_k_targets: int,
    min_cells: int,
    top_k_values: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate edge-ranking signal against independent perturbation datasets."""
    rng = np.random.default_rng(seed)
    alias_map = load_hgnc_alias_map(
        repo_root / "single_cell_mechinterp/external/hgnc_complete_set.txt"
    )

    datasets = [
        {
            "dataset": "adamson",
            "path": repo_root / "single_cell_mechinterp/data/perturb/adamson/perturb_processed_symbols.h5ad",
            "obs_key": "condition",
            "control_labels": {"ctrl"},
            "delimiter": "+",
            "allow_multi": False,
        },
        {
            "dataset": "dixit_13d",
            "path": repo_root / "single_cell_mechinterp/data/perturb/dixit/perturb_processed_symbols.h5ad",
            "obs_key": "condition",
            "control_labels": {"control"},
            "delimiter": None,
            "allow_multi": False,
        },
        {
            "dataset": "dixit_7d",
            "path": repo_root / "single_cell_mechinterp/data/perturb/dixit_7_days/perturb_processed_symbols.h5ad",
            "obs_key": "condition",
            "control_labels": {"control"},
            "delimiter": None,
            "allow_multi": False,
        },
        {
            "dataset": "shifrut",
            "path": repo_root / "single_cell_mechinterp/data/perturb/shifrut/perturb_processed_symbols.h5ad",
            "obs_key": "condition",
            "control_labels": {"control"},
            "delimiter": None,
            "allow_multi": False,
        },
    ]

    scored_edges = edges.copy()
    scored_edges["source_norm"] = scored_edges["source"].map(lambda value: canonical_symbol(str(value), alias_map))
    scored_edges["target_norm"] = scored_edges["target"].map(lambda value: canonical_symbol(str(value), alias_map))

    reference_rows: list[dict[str, float | int | str]] = []
    metric_rows: list[dict[str, float | int | str]] = []
    hub_rows: list[dict[str, float | int | str]] = []
    enrichment_rows: list[dict[str, float | int | str]] = []
    labeled_candidate_rows: list[dict[str, float | int | str]] = []

    for dataset in datasets:
        dataset_name = str(dataset["dataset"])
        dataset_path = Path(dataset["path"])
        if not dataset_path.exists():
            reference_rows.append(
                {
                    "dataset": dataset_name,
                    "status": "missing_dataset",
                    "dataset_path": str(dataset_path),
                }
            )
            continue

        try:
            reference_edges, reference_sources, summary = build_perturbation_reference_edges(
                dataset_path=dataset_path,
                obs_key=str(dataset["obs_key"]),
                control_labels=set(dataset["control_labels"]),
                delimiter=dataset["delimiter"],
                allow_multi=bool(dataset["allow_multi"]),
                top_k_targets=top_k_targets,
                min_cells=min_cells,
                alias_map=alias_map,
            )
        except Exception as exc:  # noqa: BLE001
            reference_rows.append(
                {
                    "dataset": dataset_name,
                    "status": "error",
                    "dataset_path": str(dataset_path),
                    "error": str(exc),
                }
            )
            continue

        reference_rows.append(
            {
                "dataset": dataset_name,
                "status": "ok",
                "dataset_path": str(dataset_path),
                **summary,
            }
        )
        if not reference_sources or not reference_edges:
            continue

        subset = scored_edges[scored_edges["source_norm"].isin(reference_sources)].copy()
        if subset.empty:
            continue

        subset["label_perturbation"] = [
            int((source, target) in reference_edges)
            for source, target in zip(subset["source_norm"], subset["target_norm"])
        ]
        labels = subset["label_perturbation"].to_numpy(dtype=int)
        source_groups = subset["source_norm"].astype(str).to_numpy()
        for _, row in subset.iterrows():
            labeled_candidate_rows.append(
                {
                    "dataset": dataset_name,
                    "source": str(row["source_norm"]),
                    "target": str(row["target_norm"]),
                    "label_perturbation": int(row["label_perturbation"]),
                    "attention_mean_score": float(row["attention_mean_score"]),
                    "causal_mean_abs_score": float(row["causal_mean_abs_score"]),
                    "invariance_score": float(row["invariance_score"]),
                    "source_hub_degree": float(row["source_hub_degree"]),
                }
            )
        n_pos = int(labels.sum())
        n_neg = int((labels == 0).sum())
        if n_pos < 2 or n_neg < 2:
            continue

        for score_family, score_column in score_columns.items():
            values = subset[score_column].to_numpy(dtype=float)
            observed_aupr = safe_aupr(labels, values)
            observed_auroc = safe_auroc(labels, values)

            perm_aupr_values: list[float] = []
            perm_auroc_values: list[float] = []
            for _ in range(permutations):
                perm_labels = permute_labels_within_groups(labels, source_groups, rng)
                perm_aupr_values.append(safe_aupr(perm_labels, values))
                perm_auroc_values.append(safe_auroc(perm_labels, values))

            perm_aupr = np.array([value for value in perm_aupr_values if not np.isnan(value)], dtype=float)
            perm_auroc = np.array([value for value in perm_auroc_values if not np.isnan(value)], dtype=float)
            perm_aupr_p = (
                float((1 + np.sum(perm_aupr >= observed_aupr)) / (len(perm_aupr) + 1))
                if perm_aupr.size
                else float("nan")
            )
            perm_auroc_p = (
                float((1 + np.sum(perm_auroc >= observed_auroc)) / (len(perm_auroc) + 1))
                if perm_auroc.size
                else float("nan")
            )

            metric_rows.append(
                {
                    "dataset": dataset_name,
                    "score_family": score_family,
                    "n_edges": int(len(subset)),
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "label_prevalence": float(n_pos / len(subset)),
                    "aupr": observed_aupr,
                    "auroc": observed_auroc,
                    "perm_aupr_mean": float(np.mean(perm_aupr)) if perm_aupr.size else float("nan"),
                    "perm_aupr_p95": float(np.quantile(perm_aupr, 0.95)) if perm_aupr.size else float("nan"),
                    "perm_aupr_p_value": perm_aupr_p,
                    "perm_auroc_mean": float(np.mean(perm_auroc)) if perm_auroc.size else float("nan"),
                    "perm_auroc_p95": float(np.quantile(perm_auroc, 0.95)) if perm_auroc.size else float("nan"),
                    "perm_auroc_p_value": perm_auroc_p,
                    "n_reference_edges": int(len(reference_edges)),
                    "n_reference_sources": int(len(reference_sources)),
                    "permutation_scheme": "within source",
                }
            )

        hub_values = subset["source_hub_degree"].to_numpy(dtype=float)
        hub_aupr = safe_aupr(labels, hub_values)
        hub_auroc = safe_auroc(labels, hub_values)
        hub_rows.append(
            {
                "dataset": dataset_name,
                "predictor": "hub_source",
                "n_edges": int(len(subset)),
                "n_pos": n_pos,
                "n_neg": n_neg,
                "aupr": hub_aupr,
                "auroc": hub_auroc,
            }
        )

        for score_family, score_column in score_columns.items():
            values = subset[score_column].to_numpy(dtype=float)
            hub_rows.append(
                {
                    "dataset": dataset_name,
                    "predictor": score_family,
                    "n_edges": int(len(subset)),
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "aupr": safe_aupr(labels, values),
                    "auroc": safe_auroc(labels, values),
                }
            )

            ranked = subset.assign(score=values).sort_values("score", ascending=False)
            ranked_pairs = list(zip(ranked["source_norm"], ranked["target_norm"]))
            ranked_sources = list(ranked["source_norm"])
            for top_k in top_k_values:
                if top_k > len(ranked_pairs):
                    continue
                top_pairs = ranked_pairs[:top_k]
                observed, null_mean, null_p95, p_value, fold = source_matched_overlap_test(
                    top_pairs=top_pairs,
                    candidate_pairs=ranked_pairs,
                    candidate_sources=ranked_sources,
                    reference_edges=reference_edges,
                    permutations=permutations,
                    rng=rng,
                )
                enrichment_rows.append(
                    {
                        "dataset": dataset_name,
                        "score_family": score_family,
                        "top_k": int(top_k),
                        "n_candidates": int(len(ranked_pairs)),
                        "observed_overlap": observed,
                        "null_overlap_mean": null_mean,
                        "null_overlap_p95": null_p95,
                        "perm_p_value": p_value,
                        "fold_over_source_matched_null": fold,
                    }
                )

    reference_df = pd.DataFrame(
        reference_rows,
        columns=[
            "dataset",
            "status",
            "dataset_path",
            "error",
            "n_cells",
            "n_genes",
            "n_control_cells",
            "n_unique_conditions",
            "n_used_conditions",
            "n_cells_in_used_conditions",
            "n_reference_sources",
            "n_reference_edges",
            "top_k_targets",
            "min_cells",
        ],
    )
    if not reference_df.empty:
        reference_df = reference_df.sort_values(["dataset"]).reset_index(drop=True)

    metrics_df = pd.DataFrame(
        metric_rows,
        columns=[
            "dataset",
            "score_family",
            "n_edges",
            "n_pos",
            "n_neg",
            "label_prevalence",
            "aupr",
            "auroc",
            "perm_aupr_mean",
            "perm_aupr_p95",
            "perm_aupr_p_value",
            "perm_auroc_mean",
            "perm_auroc_p95",
            "perm_auroc_p_value",
            "n_reference_edges",
            "n_reference_sources",
            "permutation_scheme",
        ],
    )
    if not metrics_df.empty:
        metrics_df = metrics_df.sort_values(["dataset", "score_family"]).reset_index(drop=True)
        metrics_df["perm_aupr_q_value_bh"] = benjamini_hochberg_qvalues(
            metrics_df["perm_aupr_p_value"].to_numpy(dtype=float)
        )
        metrics_df["perm_auroc_q_value_bh"] = benjamini_hochberg_qvalues(
            metrics_df["perm_auroc_p_value"].to_numpy(dtype=float)
        )

    hub_df = pd.DataFrame(
        hub_rows,
        columns=[
            "dataset",
            "predictor",
            "n_edges",
            "n_pos",
            "n_neg",
            "aupr",
            "auroc",
        ],
    )
    if not hub_df.empty:
        hub_df = hub_df.sort_values(["dataset", "predictor"]).reset_index(drop=True)

    enrichment_df = pd.DataFrame(
        enrichment_rows,
        columns=[
            "dataset",
            "score_family",
            "top_k",
            "n_candidates",
            "observed_overlap",
            "null_overlap_mean",
            "null_overlap_p95",
            "perm_p_value",
            "fold_over_source_matched_null",
        ],
    )
    if not enrichment_df.empty:
        enrichment_df = enrichment_df.sort_values(["dataset", "score_family", "top_k"]).reset_index(drop=True)
        enrichment_df["perm_q_value_bh"] = benjamini_hochberg_qvalues(
            enrichment_df["perm_p_value"].to_numpy(dtype=float)
        )

    if not hub_df.empty and "hub_source" in set(hub_df["predictor"]):
        hub_baseline = (
            hub_df[hub_df["predictor"] == "hub_source"][["dataset", "aupr", "auroc"]]
            .rename(columns={"aupr": "hub_aupr", "auroc": "hub_auroc"})
            .copy()
        )
        hub_df = hub_df.merge(hub_baseline, on="dataset", how="left")
        hub_df["delta_aupr_vs_hub"] = hub_df["aupr"] - hub_df["hub_aupr"]
        hub_df["delta_auroc_vs_hub"] = hub_df["auroc"] - hub_df["hub_auroc"]

    labeled_candidates_df = pd.DataFrame(
        labeled_candidate_rows,
        columns=[
            "dataset",
            "source",
            "target",
            "label_perturbation",
            "attention_mean_score",
            "causal_mean_abs_score",
            "invariance_score",
            "source_hub_degree",
        ],
    )
    if not labeled_candidates_df.empty:
        labeled_candidates_df = labeled_candidates_df.sort_values(["dataset", "source", "target"]).reset_index(drop=True)

    return reference_df, metrics_df, hub_df, enrichment_df, labeled_candidates_df


def compute_perturbation_go_enrichment(
    repo_root: Path,
    labeled_candidates: pd.DataFrame,
    min_term_genes: int = 3,
) -> pd.DataFrame:
    """Compute GO enrichment for perturbation-supported target genes."""
    output_columns = [
        "scope",
        "go_term",
        "selected_with_term",
        "selected_total",
        "background_with_term",
        "background_total",
        "expected_selected",
        "fold_enrichment",
        "p_value",
        "q_value_bh",
        "n_selected_genes",
        "n_background_genes",
    ]
    if labeled_candidates.empty:
        return pd.DataFrame(columns=output_columns)

    gene2go_path = repo_root / "single_cell_mechinterp/data/perturb/gene2go_all.pkl"
    if not gene2go_path.exists():
        return pd.DataFrame(columns=output_columns)

    with gene2go_path.open("rb") as handle:
        raw_gene_to_go = pickle.load(handle)
    if not isinstance(raw_gene_to_go, dict):
        return pd.DataFrame(columns=output_columns)

    gene_to_go: dict[str, set[str]] = {}
    for gene, terms in raw_gene_to_go.items():
        gene_norm = normalize_symbol(str(gene))
        if not gene_norm:
            continue
        if isinstance(terms, (set, list, tuple)):
            normalized_terms = {str(term).strip() for term in terms if str(term).strip()}
            if normalized_terms:
                gene_to_go[gene_norm] = normalized_terms

    rows: list[pd.DataFrame] = []
    scopes = ["pooled"] + sorted(labeled_candidates["dataset"].unique())
    for scope in scopes:
        if scope == "pooled":
            frame = labeled_candidates.copy()
        else:
            frame = labeled_candidates[labeled_candidates["dataset"] == scope].copy()
        if frame.empty:
            continue

        background_genes = {normalize_symbol(value) for value in frame["target"].astype(str)}
        selected_genes = {
            normalize_symbol(value)
            for value in frame.loc[frame["label_perturbation"] == 1, "target"].astype(str)
        }
        enrichment = enrich_go_terms(
            selected_genes=selected_genes,
            background_genes=background_genes,
            gene_to_go=gene_to_go,
            min_term_genes=min_term_genes,
        )
        if enrichment.empty:
            continue
        enrichment["scope"] = scope
        enrichment["n_selected_genes"] = int(len(selected_genes))
        enrichment["n_background_genes"] = int(len(background_genes))
        rows.append(enrichment)

    if not rows:
        return pd.DataFrame(columns=output_columns)

    return pd.concat(rows, ignore_index=True).sort_values(
        ["scope", "q_value_bh", "p_value", "fold_enrichment"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)[output_columns]


def sign_consistency(values: np.ndarray) -> float:
    """Return dominant sign proportion in [-1, 1]-signed values."""
    signs = np.sign(values)
    nonzero = signs[signs != 0]
    if nonzero.size == 0:
        return 1.0
    positive_share = float(np.mean(nonzero > 0))
    negative_share = float(np.mean(nonzero < 0))
    return max(positive_share, negative_share)


def compute_run_level_stability(
    raw_edges: pd.DataFrame,
    score_columns: dict[str, str],
    run_mode: str = "strict",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize between-run score stability for edges with repeated run entries."""
    if "run_mode" in raw_edges.columns:
        filtered_edges = raw_edges[raw_edges["run_mode"] == run_mode].copy()
        if filtered_edges.empty:
            filtered_edges = raw_edges.copy()
    else:
        filtered_edges = raw_edges.copy()

    id_column = "seed" if "seed" in filtered_edges.columns else "run_name"
    grouped = filtered_edges.groupby(["source", "target"], as_index=False)
    rows: list[dict[str, float | int | str]] = []

    for _, frame in grouped:
        n_runs = int(frame[id_column].nunique())
        if n_runs < 2:
            continue

        row: dict[str, float | int | str] = {
            "source": str(frame["source"].iloc[0]),
            "target": str(frame["target"].iloc[0]),
            "n_runs": n_runs,
            "label_dorothea": int(frame["label_dorothea"].max()),
            "label_trrust": int(frame["label_trrust"].max()),
        }

        for score_column in score_columns.values():
            values = frame[score_column].to_numpy(dtype=float)
            mean_value = float(np.mean(values))
            sd_value = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
            cv_value = float(sd_value / (abs(mean_value) + 1e-12))
            row[f"{score_column}_mean"] = mean_value
            row[f"{score_column}_sd"] = sd_value
            row[f"{score_column}_cv"] = cv_value
            row[f"{score_column}_sign_consistency"] = sign_consistency(values)

        row["label_union"] = int((row["label_dorothea"] == 1) or (row["label_trrust"] == 1))
        rows.append(row)

    edge_level = pd.DataFrame(rows).sort_values(["source", "target"]).reset_index(drop=True)

    summary_rows: list[dict[str, float | int | str]] = []
    subset_specs = [
        ("union_pos", edge_level["label_union"] == 1),
        ("union_neg", edge_level["label_union"] == 0),
        ("all", edge_level.index == edge_level.index),
    ]
    for subset_name, subset_mask in subset_specs:
        subset = edge_level.loc[subset_mask]
        if subset.empty:
            continue
        for score_column in score_columns.values():
            cv_col = f"{score_column}_cv"
            sign_col = f"{score_column}_sign_consistency"
            summary_rows.append(
                {
                    "subset": subset_name,
                    "score_family": score_column,
                    "n_edges": int(len(subset)),
                    "median_cv": float(subset[cv_col].median()),
                    "p90_cv": float(subset[cv_col].quantile(0.9)),
                    "median_sign_consistency": float(subset[sign_col].median()),
                }
            )

    summary = pd.DataFrame(summary_rows).sort_values(["subset", "score_family"]).reset_index(
        drop=True
    )

    gap_rows: list[dict[str, float | int | str]] = []
    for score_column in score_columns.values():
        sd_col = f"{score_column}_sd"
        if edge_level.empty:
            score_values = pd.DataFrame(columns=["source", "target", sd_col, "n_unique_values"])
        else:
            score_values = (
                edge_level[["source", "target", sd_col]]
                .merge(
                    filtered_edges.groupby(["source", "target"])[score_column]
                    .nunique()
                    .rename("n_unique_values"),
                    on=["source", "target"],
                    how="left",
                )
                .copy()
            )
        edges_with_repeats = int(len(score_values))
        nonzero_var = int((score_values[sd_col] > 0).sum())
        max_unique = 0 if score_values.empty else int(score_values["n_unique_values"].max())
        fraction_nonzero = 0.0 if edges_with_repeats == 0 else float(nonzero_var / edges_with_repeats)
        if edges_with_repeats == 0:
            interpretation = f"No repeated {run_mode}-mode seed edges available for stability estimation."
        elif nonzero_var == 0:
            interpretation = (
                f"Repeated {run_mode}-mode seed edges show zero between-run variation; "
                "results may be deterministic or under-sensitive."
            )
        else:
            interpretation = (
                f"Repeated {run_mode}-mode seed edges show measurable between-run variation; "
                "seed-level stability is estimable for this score family."
            )
        gap_rows.append(
            {
                "score_family": score_column,
                "edges_with_repeated_runs": edges_with_repeats,
                "edges_with_nonzero_between_run_variation": nonzero_var,
                "fraction_with_nonzero_between_run_variation": fraction_nonzero,
                "max_unique_values_per_edge": max_unique,
                "interpretation": interpretation,
            }
        )

    gap = pd.DataFrame(gap_rows).sort_values("score_family").reset_index(drop=True)
    return edge_level, summary, gap


def build_case_studies(edges: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Build compact biological case-study table from strong cross-reference candidates."""
    dorothea_only = edges[(edges["label_dorothea"] == 1) & (edges["label_trrust"] == 0)].copy()
    trrust_only = edges[(edges["label_trrust"] == 1) & (edges["label_dorothea"] == 0)].copy()

    dorothea_only = dorothea_only.sort_values("causal_mean_abs_score", ascending=False).head(top_n)
    dorothea_only["case_group"] = "dorothea_only_high_causal"

    trrust_only = trrust_only.sort_values("causal_mean_abs_score", ascending=False).head(top_n)
    trrust_only["case_group"] = "trrust_only_high_causal"

    both_refs = edges[(edges["label_dorothea"] == 1) & (edges["label_trrust"] == 1)].copy()
    both_refs = both_refs.sort_values("invariance_score", ascending=False).head(top_n)
    both_refs["case_group"] = "dual_reference_high_invariance"

    columns = [
        "case_group",
        "source",
        "target",
        "support_runs",
        "attention_mean_score",
        "causal_mean_abs_score",
        "invariance_score",
        "label_dorothea",
        "label_trrust",
    ]
    cases = pd.concat([dorothea_only, trrust_only, both_refs], ignore_index=True)
    return cases[columns]


def plot_calibration_shift(calibration_shift: pd.DataFrame, output_path: Path) -> None:
    """Plot absolute Cohen's d shift from baseline to expanded calibration."""
    union = calibration_shift[calibration_shift["label_set"] == "union"].copy()
    union = union.sort_values("score_type")

    plt.figure(figsize=(7.0, 4.5))
    x = np.arange(len(union))
    width = 0.35

    plt.bar(x - width / 2, union["abs_cohen_d_baseline"], width=width, label="baseline")
    plt.bar(x + width / 2, union["abs_cohen_d_expanded"], width=width, label="expanded")

    plt.xticks(x, union["score_type"])
    plt.ylabel("|Cohen's d|")
    plt.title("Effect-Size Calibration Shift (Union Labels)")
    plt.grid(axis="y", alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_dependence_thresholds(dep_thresholds: pd.DataFrame, output_path: Path) -> None:
    """Plot correlated-test detectability thresholds as a function of rho."""
    plt.figure(figsize=(8.0, 5.0))
    subset = dep_thresholds[dep_thresholds["signal_family"].isin(["attention", "causal"])]

    for family, frame in subset.groupby("signal_family"):
        frame = frame.sort_values("rho")
        plt.plot(frame["rho"], frame["n_cells_tpr80"], marker="o", label=family)

    plt.xlabel("Equicorrelation rho among test statistics")
    plt.ylabel("Cells for mean TPR >= 0.8")
    plt.title("Dependence Sensitivity of Detectability Thresholds")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_non_mar_bias(non_mar: pd.DataFrame, output_path: Path) -> None:
    """Plot observed precision bias under non-MAR mechanisms at K=20."""
    subset = non_mar[(non_mar["top_k"] == 20) & (non_mar["coverage"] == 0.3)].copy()
    mechanisms = ["mar", "mnar_easy_score", "mnar_hard_score", "mnar_hub_source"]
    subset["mechanism"] = pd.Categorical(subset["mechanism"], categories=mechanisms, ordered=True)
    subset = subset.sort_values(["score_family", "mechanism"])

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), sharey=True)
    family_order = ["attention", "causal", "invariance"]

    for ax, family in zip(axes, family_order):
        frame = subset[subset["score_family"] == family]
        ax.bar(frame["mechanism"], frame["precision_bias_mean"], color="#4C72B0")
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.set_title(family)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Observed - true precision")
    fig.suptitle("Non-MAR Label Missingness Bias (coverage=0.3, K=20)")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_perturbation_aupr(perturb_metrics: pd.DataFrame, output_path: Path) -> None:
    """Plot perturbation-validation AUPR by dataset and score family."""
    if perturb_metrics.empty:
        return
    plot_df = perturb_metrics.copy()
    datasets = list(plot_df["dataset"].drop_duplicates())
    families = ["attention", "causal", "invariance"]

    x = np.arange(len(datasets))
    width = 0.24

    plt.figure(figsize=(9.0, 4.8))
    for idx, family in enumerate(families):
        values = []
        for dataset in datasets:
            row = plot_df[(plot_df["dataset"] == dataset) & (plot_df["score_family"] == family)]
            values.append(float(row["aupr"].iloc[0]) if not row.empty else np.nan)
        plt.bar(x + (idx - 1) * width, values, width=width, label=family)

    plt.xticks(x, datasets, rotation=20)
    plt.ylabel("AUPR")
    plt.title("Independent Perturbation Validation by Score Family")
    plt.grid(axis="y", alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run follow-up identifiability analyses for subproject 26.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--bootstrap", type=int, default=4000)
    parser.add_argument("--n-tests", type=int, default=12000)
    parser.add_argument("--replicates", type=int, default=60)
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--perturb-top-k-targets", type=int, default=2000)
    parser.add_argument("--perturb-min-cells", type=int, default=20)
    parser.add_argument("--perturb-top-k-values", default="10,20,40")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    perturb_top_k_values = [
        int(value.strip())
        for value in str(args.perturb_top_k_values).split(",")
        if value.strip()
    ]
    perturb_top_k_values = sorted({value for value in perturb_top_k_values if value > 0})
    if not perturb_top_k_values:
        raise ValueError("perturb-top-k-values must include at least one positive integer.")

    repo_root = Path(__file__).resolve().parents[2]
    project_root = Path(__file__).resolve().parents[1]
    outputs_tables = project_root / "outputs/tables"
    outputs_figures = project_root / "outputs/figures"
    outputs_tables.mkdir(parents=True, exist_ok=True)
    outputs_figures.mkdir(parents=True, exist_ok=True)

    # Follow-up A: expanded perturbation-backed calibration.
    raw_edges, expanded_edges = load_expanded_edge_scores(repo_root)
    raw_edges.to_csv(outputs_tables / "expanded_calibration_edges_raw.csv", index=False)
    expanded_edges.to_csv(outputs_tables / "expanded_calibration_edges_aggregated.csv", index=False)

    expanded_calibration = calibrate_from_table(
        table=expanded_edges,
        seed=args.seed,
        bootstrap=args.bootstrap,
        label_suffix="expanded_perturbation_backed",
    )
    expanded_calibration.to_csv(outputs_tables / "expanded_effect_size_calibration.csv", index=False)

    baseline_path = outputs_tables / "effect_size_calibration.csv"
    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path).copy()
        baseline = baseline.rename(
            columns={
                "abs_cohen_d": "abs_cohen_d_baseline",
                "cohen_d": "cohen_d_baseline",
                "n_pos": "n_pos_baseline",
                "n_neg": "n_neg_baseline",
            }
        )
        merged = expanded_calibration.merge(
            baseline[
                [
                    "label_set",
                    "score_type",
                    "abs_cohen_d_baseline",
                    "cohen_d_baseline",
                    "n_pos_baseline",
                    "n_neg_baseline",
                ]
            ],
            on=["label_set", "score_type"],
            how="left",
        )
        merged = merged.rename(
            columns={
                "abs_cohen_d": "abs_cohen_d_expanded",
                "cohen_d": "cohen_d_expanded",
                "n_pos": "n_pos_expanded",
                "n_neg": "n_neg_expanded",
            }
        )
        merged["abs_d_shift"] = merged["abs_cohen_d_expanded"] - merged["abs_cohen_d_baseline"]
        merged.to_csv(outputs_tables / "effect_size_calibration_shift.csv", index=False)
        plot_calibration_shift(
            calibration_shift=merged,
            output_path=outputs_figures / "followup_calibration_shift.png",
        )

    # Effect sizes for downstream follow-up blocks (union labels).
    union = expanded_calibration[expanded_calibration["label_set"] == "union"]
    effect_sizes = {
        "attention": float(union.loc[union["score_type"] == "attention", "abs_cohen_d"].iloc[0]),
        "causal": float(union.loc[union["score_type"] == "causal", "abs_cohen_d"].iloc[0]),
        "invariance": float(union.loc[union["score_type"] == "invariance", "abs_cohen_d"].iloc[0]),
    }

    # Follow-up B: dependence-aware corrections + correlated simulation.
    dep_bounds = build_dependence_adjusted_bounds(
        effect_sizes=effect_sizes,
        m_tests_list=[args.n_tests, 23_064_006, 2_503_651_332],
        rho_values=[0.0, 0.1, 0.3, 0.5],
        alpha=0.05,
        power=0.8,
    )
    dep_bounds.to_csv(outputs_tables / "dependence_adjusted_sample_complexity.csv", index=False)

    dep_sim = run_dependence_simulation_grid(
        effect_sizes=effect_sizes,
        n_tests=args.n_tests,
        true_edge_rate=3e-4,
        q_level=0.1,
        rho_values=[0.0, 0.1, 0.3, 0.5],
        n_cells_grid=[40, 80, 120, 180, 260, 360, 500, 700, 900, 1200, 1600],
        replicates=args.replicates,
        seed=args.seed,
    )
    dep_sim.to_csv(outputs_tables / "dependence_simulation_summary.csv", index=False)

    # Extract simulation-based n_cells threshold for mean TPR>=0.8.
    dep_threshold_rows: list[dict[str, float | int | str]] = []
    for (signal_family, rho), frame in dep_sim.groupby(["signal_family", "rho"]):
        frame = frame.sort_values("n_cells")
        reached = frame[frame["tpr_mean"] >= 0.8]
        dep_threshold_rows.append(
            {
                "signal_family": signal_family,
                "rho": rho,
                "n_cells_tpr80": int(reached.iloc[0]["n_cells"]) if not reached.empty else np.nan,
                "fdr_at_max_cells": float(frame.iloc[-1]["fdr_mean"]),
            }
        )
    dep_thresholds = pd.DataFrame(dep_threshold_rows).sort_values(["signal_family", "rho"])
    dep_thresholds.to_csv(outputs_tables / "dependence_simulation_tpr80_thresholds.csv", index=False)
    plot_dependence_thresholds(
        dep_thresholds=dep_thresholds,
        output_path=outputs_figures / "followup_dependence_thresholds.png",
    )

    # Follow-up C1: non-MAR missingness stress.
    score_columns = {
        "attention": "attention_mean_score",
        "causal": "causal_mean_abs_score",
        "invariance": "invariance_score",
    }
    non_mar = run_non_mar_stress(
        edges=expanded_edges,
        score_columns=score_columns,
        coverages=[0.1, 0.3, 0.5, 0.7],
        topk_values=perturb_top_k_values,
        replicates=args.replicates,
        seed=args.seed,
    )
    non_mar.to_csv(outputs_tables / "non_mar_precision_bias_summary.csv", index=False)
    plot_non_mar_bias(
        non_mar=non_mar,
        output_path=outputs_figures / "followup_non_mar_bias.png",
    )

    # Follow-up C2: held-out cross-reference biological plausibility checks.
    cross_ref = compute_cross_reference_validation(
        edges=expanded_edges,
        score_columns=score_columns,
        top_k_values=perturb_top_k_values,
    )
    cross_ref.to_csv(outputs_tables / "cross_reference_validation.csv", index=False)

    cross_ref_hub = compute_cross_reference_hub_baseline(
        edges=expanded_edges,
        score_columns=score_columns,
    )
    cross_ref_hub.to_csv(outputs_tables / "cross_reference_hub_baseline.csv", index=False)

    cross_ref_perm = compute_cross_reference_permutation_validation(
        edges=expanded_edges,
        score_columns=score_columns,
        permutations=args.permutations,
        seed=args.seed,
    )
    cross_ref_perm.to_csv(outputs_tables / "cross_reference_permutation_validation.csv", index=False)

    case_studies = build_case_studies(expanded_edges, top_n=10)
    case_studies.to_csv(outputs_tables / "cross_reference_case_studies.csv", index=False)

    # Follow-up C3: external perturbation-grounded biological validation.
    (
        perturb_reference_summary,
        perturb_metrics,
        perturb_hub,
        perturb_enrichment,
        perturb_labeled_candidates,
    ) = compute_perturbation_biological_validation(
        repo_root=repo_root,
        edges=expanded_edges,
        score_columns=score_columns,
        permutations=args.permutations,
        seed=args.seed + 13,
        top_k_targets=args.perturb_top_k_targets,
        min_cells=args.perturb_min_cells,
        top_k_values=perturb_top_k_values,
    )
    perturb_reference_summary.to_csv(
        outputs_tables / "perturbation_reference_summary.csv",
        index=False,
    )
    perturb_metrics.to_csv(
        outputs_tables / "perturbation_validation_metrics.csv",
        index=False,
    )
    perturb_hub.to_csv(
        outputs_tables / "perturbation_validation_hub_baseline.csv",
        index=False,
    )
    perturb_enrichment.to_csv(
        outputs_tables / "perturbation_validation_topk_enrichment.csv",
        index=False,
    )
    perturb_labeled_candidates.to_csv(
        outputs_tables / "perturbation_labeled_candidates.csv",
        index=False,
    )
    perturb_go_enrichment = compute_perturbation_go_enrichment(
        repo_root=repo_root,
        labeled_candidates=perturb_labeled_candidates,
        min_term_genes=3,
    )
    perturb_go_enrichment.to_csv(
        outputs_tables / "perturbation_target_go_enrichment.csv",
        index=False,
    )
    if perturb_metrics.empty:
        raise RuntimeError(
            "Perturbation validation produced no usable metrics. Increase --perturb-top-k-targets "
            "or expand calibration edge overlap with perturbation datasets."
        )
    plot_perturbation_aupr(
        perturb_metrics=perturb_metrics,
        output_path=outputs_figures / "followup_perturbation_validation_aupr.png",
    )

    stability_edges, stability_summary, stability_gap = compute_run_level_stability(
        raw_edges=raw_edges,
        score_columns=score_columns,
        run_mode="strict",
    )
    stability_edges.to_csv(outputs_tables / "run_level_stability_edges.csv", index=False)
    stability_summary.to_csv(outputs_tables / "run_level_stability_summary.csv", index=False)
    stability_gap.to_csv(outputs_tables / "run_level_stability_identifiability_gap.csv", index=False)

    relaxed_edges, relaxed_summary, relaxed_gap = compute_run_level_stability(
        raw_edges=raw_edges,
        score_columns=score_columns,
        run_mode="relaxed",
    )
    relaxed_edges.to_csv(outputs_tables / "run_level_stability_edges_relaxed.csv", index=False)
    relaxed_summary.to_csv(outputs_tables / "run_level_stability_summary_relaxed.csv", index=False)
    relaxed_gap.to_csv(
        outputs_tables / "run_level_stability_identifiability_gap_relaxed.csv",
        index=False,
    )

    print("Follow-up identifiability extensions complete.")
    print(f"Tables: {outputs_tables}")
    print(f"Figures: {outputs_figures}")


if __name__ == "__main__":
    main()
