#!/usr/bin/env python3
"""Run Idea 04 study: identifiability bounds for GRN recovery from model internals.

This workflow is intentionally low-compute and theory-first. It combines:
1. Real dataset inventory from `single_cell_mechinterp/data`.
2. Existing evaluation outputs from `network_inference/outputs`.
3. Closed-form bounds for multiple-testing sample complexity.
4. Partial-label precision ceilings under incomplete reference coverage.
5. Lightweight synthetic validation of detectability and FDR behavior.
"""

from __future__ import annotations

import argparse
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SignalFamily:
    """Standardized signal strength used for sample-complexity calculations."""

    name: str
    effect_size: float


@dataclass(frozen=True)
class SimulationScenario:
    """Simulation noise/estimation setting for detectability validation."""

    name: str
    noise_model: str
    tail_inflation: float


def normal_quantile(probability: float) -> float:
    """Return standard normal quantile for probability in (0, 1)."""
    if probability <= 0.0 or probability >= 1.0:
        raise ValueError(f"Probability must be in (0, 1), got {probability}.")
    return statistics.NormalDist().inv_cdf(probability)


def benjamini_hochberg_mask(p_values: np.ndarray, q_level: float) -> np.ndarray:
    """Return discovery mask selected by Benjamini-Hochberg at target FDR q_level."""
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
    """Convert z-scores to two-sided p-values using standard normal CDF."""
    normal = statistics.NormalDist()
    abs_z = np.abs(z_scores)
    return np.array(
        [2.0 * (1.0 - normal.cdf(float(value))) for value in abs_z],
        dtype=float,
    )


def sample_complexity(
    effect_size: float,
    alpha: float,
    power: float,
    m_tests: int,
    tail_inflation: float = 1.0,
) -> int:
    """Closed-form required sample size for two-sided z-style testing.

    Formula:
      n* = ((z_(1-alpha_eff/2) + z_(power)) * tail_inflation / effect_size)^2
      alpha_eff = alpha / m_tests  (Bonferroni)

    Here effect_size is standardized (mean difference in units of sigma).
    """
    if effect_size <= 0.0:
        raise ValueError("effect_size must be positive.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1).")
    if not (0.0 < power < 1.0):
        raise ValueError("power must be in (0, 1).")
    if m_tests < 1:
        raise ValueError("m_tests must be >= 1.")
    if tail_inflation <= 0.0:
        raise ValueError("tail_inflation must be positive.")

    alpha_eff = alpha / m_tests
    z_alpha = normal_quantile(1.0 - alpha_eff / 2.0)
    z_power = normal_quantile(power)
    required_n = ((z_alpha + z_power) * tail_inflation / effect_size) ** 2
    return int(math.ceil(required_n))


def read_h5ad_dimensions(path: Path) -> tuple[int | None, int | None]:
    """Read n_obs/n_vars from an .h5ad file without loading matrix data into memory."""
    n_obs: int | None = None
    n_vars: int | None = None

    with h5py.File(path, "r") as handle:
        if "obs" in handle and "_index" in handle["obs"]:
            n_obs = int(handle["obs"]["_index"].shape[0])
        elif "X" in handle and isinstance(handle["X"], h5py.Group) and "indptr" in handle["X"]:
            n_obs = int(handle["X"]["indptr"].shape[0] - 1)
        elif "X" in handle and isinstance(handle["X"], h5py.Dataset):
            n_obs = int(handle["X"].shape[0])

        if "var" in handle and "_index" in handle["var"]:
            n_vars = int(handle["var"]["_index"].shape[0])
        elif "X" in handle and isinstance(handle["X"], h5py.Dataset):
            n_vars = int(handle["X"].shape[1])
        elif "X" in handle and isinstance(handle["X"], h5py.Group) and "shape" in handle["X"]:
            shape = handle["X"]["shape"][()]
            if len(shape) == 2:
                n_vars = int(shape[1])

    return n_obs, n_vars


def collect_dataset_inventory(repo_root: Path) -> pd.DataFrame:
    """Collect cell/gene counts for core raw and perturbation datasets."""
    relative_paths = [
        "single_cell_mechinterp/data/raw/tabula_sapiens_kidney.h5ad",
        "single_cell_mechinterp/data/raw/tabula_sapiens_lung.h5ad",
        "single_cell_mechinterp/data/raw/tabula_sapiens_immune.h5ad",
        "single_cell_mechinterp/data/raw/tabula_sapiens_immune_subset_20000.h5ad",
        "single_cell_mechinterp/data/perturb/adamson/perturb_processed_symbols.h5ad",
        "single_cell_mechinterp/data/perturb/dixit/perturb_processed_symbols.h5ad",
        "single_cell_mechinterp/data/perturb/dixit_7_days/perturb_processed_symbols.h5ad",
        "single_cell_mechinterp/data/perturb/shifrut/perturb_processed_symbols.h5ad",
    ]

    rows: list[dict[str, float | int | str]] = []
    for rel in relative_paths:
        absolute = repo_root / rel
        if not absolute.exists():
            continue
        n_obs, n_vars = read_h5ad_dimensions(absolute)
        if "data/raw" in rel:
            dataset_kind = "raw_tissue"
        else:
            dataset_kind = "perturbation"

        rows.append(
            {
                "dataset_path": rel,
                "dataset_kind": dataset_kind,
                "n_cells": n_obs,
                "n_genes": n_vars,
                "file_size_gb": round(absolute.stat().st_size / (1024**3), 4),
            }
        )

    inventory = pd.DataFrame(rows)
    if inventory.empty:
        raise RuntimeError(
            "No h5ad files found under single_cell_mechinterp/data for inventory."
        )
    return inventory.sort_values(["dataset_kind", "dataset_path"]).reset_index(drop=True)


def load_evaluation_tables(repo_root: Path) -> pd.DataFrame:
    """Load edge-evaluation outputs used to anchor candidate/reference scale terms."""
    table_specs = [
        (
            "probe_priors_restricted",
            "network_inference/outputs/score_eval_probe_priors.csv",
            ",",
        ),
        (
            "probe_priors_full_genes",
            "network_inference/outputs/score_eval_probe_priors_full_genes.csv",
            ",",
        ),
        (
            "probe_priors_full_genes_omnipath",
            "network_inference/outputs/score_eval_probe_priors_full_genes_omnipath.csv",
            ",",
        ),
        (
            "grn_baselines_immune",
            "network_inference/outputs/score_eval_grn_baselines_immune.csv",
            ",",
        ),
    ]

    frames: list[pd.DataFrame] = []
    for table_label, rel_path, sep in table_specs:
        path = repo_root / rel_path
        if not path.exists():
            continue
        frame = pd.read_csv(path, sep=sep)
        frame["table_label"] = table_label
        frame["source_path"] = rel_path
        frames.append(frame)

    if not frames:
        raise RuntimeError(
            "No evaluation tables found in network_inference/outputs; cannot anchor bounds."
        )

    combined = pd.concat(frames, ignore_index=True)
    numeric_cols = [
        "precision",
        "recall",
        "f1",
        "aupr",
        "pred_edges",
        "true_edges",
        "candidate_edges",
        "ref_nodes",
        "overlap_nodes",
        "ref_node_overlap_pct",
        "gene_universe_overlap_pct",
    ]
    for column in numeric_cols:
        if column in combined.columns:
            combined[column] = pd.to_numeric(combined[column], errors="coerce")

    if "reference_excluded" in combined.columns:
        combined["reference_excluded"] = combined["reference_excluded"].astype(bool)

    combined["sparsity_prevalence"] = combined["true_edges"] / combined["candidate_edges"]
    combined["hard_labeled_precision_ceiling"] = np.minimum(
        1.0,
        combined["true_edges"] / combined["pred_edges"],
    )
    combined["precision_enrichment_vs_random"] = (
        combined["precision"] / combined["sparsity_prevalence"]
    )
    combined["ceiling_utilization"] = (
        combined["precision"] / combined["hard_labeled_precision_ceiling"]
    )

    return combined


def cohen_d(pos: np.ndarray, neg: np.ndarray) -> float:
    """Compute standardized mean difference between positive and negative groups."""
    if pos.size < 2 or neg.size < 2:
        raise ValueError("Need at least two samples in each group for Cohen's d.")

    var_pos = float(np.var(pos, ddof=1))
    var_neg = float(np.var(neg, ddof=1))
    pooled = math.sqrt((var_pos + var_neg) / 2.0)
    if pooled <= 0.0:
        raise ValueError("Pooled variance is zero; cannot compute Cohen's d.")
    return float((np.mean(pos) - np.mean(neg)) / pooled)


def bootstrap_cohen_d(
    pos: np.ndarray,
    neg: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
) -> tuple[float, float]:
    """Bootstrap confidence interval for Cohen's d."""
    draws: list[float] = []
    for _ in range(n_boot):
        pos_boot = rng.choice(pos, size=pos.size, replace=True)
        neg_boot = rng.choice(neg, size=neg.size, replace=True)
        try:
            draws.append(cohen_d(pos_boot, neg_boot))
        except ValueError:
            continue

    if not draws:
        return float("nan"), float("nan")

    low, high = np.quantile(np.array(draws), [0.025, 0.975])
    return float(low), float(high)


def calibrate_effect_sizes(
    repo_root: Path,
    seed: int,
    n_boot: int,
) -> pd.DataFrame:
    """Estimate empirical standardized effect sizes from existing edge-score outputs."""
    edge_scores_path = (
        repo_root / "single_cell_mechinterp/outputs/invariant_causal_edges/results/edge_scores.tsv"
    )
    if not edge_scores_path.exists():
        raise RuntimeError(
            "Missing edge score table for calibration: "
            "single_cell_mechinterp/outputs/invariant_causal_edges/results/edge_scores.tsv"
        )

    df = pd.read_csv(edge_scores_path, sep="\t")
    required_columns = [
        "attention_mean_score",
        "causal_mean_abs_score",
        "invariance_score",
        "label_dorothea",
        "label_trrust",
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise RuntimeError(f"Missing calibration columns in edge_scores.tsv: {missing}")

    df["label_union"] = ((df["label_dorothea"] == 1) | (df["label_trrust"] == 1)).astype(int)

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

    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []

    for label_name, label_column in label_columns.items():
        for score_name, score_column in score_columns.items():
            pos = df.loc[df[label_column] == 1, score_column].to_numpy(dtype=float)
            neg = df.loc[df[label_column] == 0, score_column].to_numpy(dtype=float)
            if pos.size < 2 or neg.size < 2:
                continue

            d_value = cohen_d(pos, neg)
            ci_low, ci_high = bootstrap_cohen_d(pos, neg, rng=rng, n_boot=n_boot)
            rows.append(
                {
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
                }
            )

    calibration = pd.DataFrame(rows)
    if calibration.empty:
        raise RuntimeError("Could not compute any empirical effect-size calibrations.")

    return calibration.sort_values(["label_set", "score_type"]).reset_index(drop=True)


def select_signal_families(calibration: pd.DataFrame) -> list[SignalFamily]:
    """Select attention/intervention effect sizes from union-reference calibration."""
    anchors = calibration[calibration["label_set"] == "union"]
    if anchors.empty:
        raise RuntimeError("Expected union calibration rows but none were found.")

    def pick_abs_d(score_type: str) -> float:
        subset = anchors[anchors["score_type"] == score_type]
        if subset.empty:
            raise RuntimeError(f"Missing calibration for score_type={score_type}")
        value = float(subset.iloc[0]["abs_cohen_d"])
        return max(value, 1e-6)

    attention_d = pick_abs_d("attention")
    causal_d = pick_abs_d("causal")
    invariance_d = pick_abs_d("invariance")

    return [
        SignalFamily(name="attention_like", effect_size=attention_d),
        SignalFamily(name="intervention_like", effect_size=causal_d),
        SignalFamily(name="invariance_like", effect_size=invariance_d),
    ]


def build_sample_complexity_grid(
    families: list[SignalFamily],
    m_tests_values: list[int],
    alpha: float,
    power: float,
) -> pd.DataFrame:
    """Generate sample-complexity table across signal families and test dimensions."""
    rows: list[dict[str, float | int | str]] = []
    for family in families:
        for m_tests in m_tests_values:
            rows.append(
                {
                    "signal_family": family.name,
                    "effect_size": family.effect_size,
                    "m_tests": int(m_tests),
                    "alpha": alpha,
                    "power": power,
                    "required_n": sample_complexity(
                        effect_size=family.effect_size,
                        alpha=alpha,
                        power=power,
                        m_tests=m_tests,
                    ),
                }
            )

    frame = pd.DataFrame(rows)
    return frame.sort_values(["signal_family", "m_tests"]).reset_index(drop=True)


def build_precision_ceiling_grid(
    evaluation: pd.DataFrame,
    coverage_values: np.ndarray,
) -> pd.DataFrame:
    """Compute expected observed precision ceiling under partial labels.

    Definitions for each method/reference row:
    - L = number of labeled true edges in the reference within candidate set
    - K = number of predicted edges
    - rho = reference coverage among true edges (assumed, in (0,1])
    - T = total true edges among candidates = L / rho

    Complete-truth precision ceiling: min(1, T / K)
    Expected observed precision ceiling under MCAR labels: rho * min(1, T / K)

    This reduces to two interpretable regimes:
    - K <= T: ceiling = rho
    - K >  T: ceiling = L / K (hard labeled-positive cap)
    """
    rows: list[dict[str, float | int | str]] = []

    subset = evaluation[
        [
            "table_label",
            "method",
            "reference",
            "pred_edges",
            "true_edges",
            "candidate_edges",
            "precision",
            "hard_labeled_precision_ceiling",
        ]
    ].dropna(subset=["pred_edges", "true_edges", "candidate_edges"])

    for row in subset.itertuples(index=False):
        pred_edges = float(row.pred_edges)
        labeled_edges = float(row.true_edges)
        if pred_edges <= 0.0 or labeled_edges < 0.0:
            continue

        for coverage in coverage_values:
            total_true = labeled_edges / coverage
            complete_precision_ceiling = min(1.0, total_true / pred_edges)
            expected_observed_ceiling = coverage * complete_precision_ceiling
            regime = "coverage_limited" if pred_edges <= total_true else "labeled_cap_limited"

            rows.append(
                {
                    "table_label": row.table_label,
                    "method": row.method,
                    "reference": row.reference,
                    "pred_edges": int(pred_edges),
                    "labeled_true_edges": int(labeled_edges),
                    "candidate_edges": int(row.candidate_edges),
                    "observed_precision": float(row.precision)
                    if pd.notna(row.precision)
                    else np.nan,
                    "coverage": float(coverage),
                    "implied_total_true_edges": float(total_true),
                    "complete_precision_ceiling": float(complete_precision_ceiling),
                    "expected_observed_precision_ceiling": float(expected_observed_ceiling),
                    "hard_labeled_precision_ceiling": float(row.hard_labeled_precision_ceiling),
                    "regime": regime,
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("Precision ceiling grid is empty; check evaluation inputs.")
    return frame


def simulate_replicate(
    rng: np.random.Generator,
    n_tests: int,
    n_cells: int,
    true_edge_rate: float,
    effect_size: float,
    q_level: float,
    scenario: SimulationScenario,
) -> tuple[float, float, int, int]:
    """Simulate one replicate and return TPR/FDR plus selected/positive counts.

    Implementation note:
    We directly simulate per-edge z-statistics instead of edge x cell matrices to keep
    runtime small while preserving the central detectability relationship:
      z_signal ~ Normal(mu * sqrt(n) / tail_inflation, 1)
      z_null   ~ Normal(0, 1)
    """
    true_mask = rng.random(n_tests) < true_edge_rate
    edge_sign = rng.choice([-1.0, 1.0], size=n_tests)
    signal_shift = effect_size * math.sqrt(n_cells) / scenario.tail_inflation

    z_scores = rng.normal(loc=0.0, scale=1.0, size=n_tests)
    z_scores[true_mask] += edge_sign[true_mask] * signal_shift
    p_values = z_to_two_sided_p_values(z_scores)
    discoveries = benjamini_hochberg_mask(p_values, q_level=q_level)

    true_positives = int(np.logical_and(discoveries, true_mask).sum())
    selected = int(discoveries.sum())
    positives = int(true_mask.sum())
    false_positives = selected - true_positives

    tpr = 0.0 if positives == 0 else true_positives / positives
    fdr = 0.0 if selected == 0 else false_positives / selected
    return tpr, fdr, selected, positives


def run_simulation_grid(
    families: list[SignalFamily],
    scenarios: list[SimulationScenario],
    n_cells_grid: list[int],
    n_tests: int,
    true_edge_rate: float,
    q_level: float,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all simulation configurations and return summary + raw replicate tables."""
    rng = np.random.default_rng(seed)
    raw_rows: list[dict[str, float | int | str]] = []

    for scenario in scenarios:
        for family in families:
            for n_cells in n_cells_grid:
                for replicate_id in range(replicates):
                    tpr, fdr, selected, positives = simulate_replicate(
                        rng=rng,
                        n_tests=n_tests,
                        n_cells=n_cells,
                        true_edge_rate=true_edge_rate,
                        effect_size=family.effect_size,
                        q_level=q_level,
                        scenario=scenario,
                    )
                    raw_rows.append(
                        {
                            "scenario": scenario.name,
                            "signal_family": family.name,
                            "n_cells": n_cells,
                            "replicate": replicate_id,
                            "tpr": tpr,
                            "fdr": fdr,
                            "selected_edges": selected,
                            "true_edges_realized": positives,
                        }
                    )

    raw = pd.DataFrame(raw_rows)
    replicate_only = raw.copy()

    summary = (
        replicate_only.groupby(["scenario", "signal_family", "n_cells"], as_index=False)
        .agg(
            tpr_mean=("tpr", "mean"),
            tpr_p05=("tpr", lambda x: float(np.quantile(x, 0.05))),
            tpr_p95=("tpr", lambda x: float(np.quantile(x, 0.95))),
            fdr_mean=("fdr", "mean"),
            fdr_p05=("fdr", lambda x: float(np.quantile(x, 0.05))),
            fdr_p95=("fdr", lambda x: float(np.quantile(x, 0.95))),
            selected_mean=("selected_edges", "mean"),
            positives_mean=("true_edges_realized", "mean"),
        )
        .sort_values(["scenario", "signal_family", "n_cells"])
        .reset_index(drop=True)
    )
    return summary, replicate_only


def plot_sample_complexity(sample_grid: pd.DataFrame, output_path: Path) -> None:
    """Plot required sample size against candidate-set testing dimension."""
    plt.figure(figsize=(8.0, 5.5))
    for family, frame in sample_grid.groupby("signal_family"):
        plt.plot(
            frame["m_tests"],
            frame["required_n"],
            marker="o",
            linewidth=2.0,
            label=family,
        )

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Number of candidate tests (m)")
    plt.ylabel("Required cells for 80% power")
    plt.title("Identifiability Sample Complexity vs Candidate Set Size")
    plt.grid(alpha=0.25, which="both")
    plt.legend(frameon=False)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def select_precision_ceiling_profiles(evaluation: pd.DataFrame) -> pd.DataFrame:
    """Pick representative method/reference rows for visualization."""
    desired_profiles = [
        ("probe_priors_full_genes", "probe_consensus", "dorothea_trrust_union_immune"),
        ("probe_priors_full_genes", "probe_consensus", "hpn_dream"),
        ("probe_priors_restricted", "probe_consensus", "dorothea_human"),
    ]

    rows: list[pd.Series] = []
    for table_label, method, reference in desired_profiles:
        mask = (
            (evaluation["table_label"] == table_label)
            & (evaluation["method"] == method)
            & (evaluation["reference"] == reference)
        )
        subset = evaluation[mask]
        if not subset.empty:
            rows.append(subset.iloc[0])

    if len(rows) < 3:
        fallback = evaluation.dropna(subset=["precision"]).head(3)
        for _, row in fallback.iterrows():
            rows.append(row)

    profiles = pd.DataFrame(rows).drop_duplicates(
        subset=["table_label", "method", "reference"]
    )
    return profiles.reset_index(drop=True)


def plot_precision_ceilings(
    precision_ceiling_grid: pd.DataFrame,
    profiles: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot expected observed precision ceiling as a function of reference coverage."""
    plt.figure(figsize=(8.2, 5.6))

    for profile in profiles.itertuples(index=False):
        mask = (
            (precision_ceiling_grid["table_label"] == profile.table_label)
            & (precision_ceiling_grid["method"] == profile.method)
            & (precision_ceiling_grid["reference"] == profile.reference)
        )
        curve = precision_ceiling_grid[mask].sort_values("coverage")
        if curve.empty:
            continue

        label = f"{profile.method} | {profile.reference} | {profile.table_label}"
        plt.plot(
            curve["coverage"],
            curve["expected_observed_precision_ceiling"],
            linewidth=2.0,
            label=label,
        )
        if pd.notna(profile.precision):
            plt.axhline(
                y=float(profile.precision),
                color="gray",
                linestyle="--",
                alpha=0.35,
                linewidth=1.0,
            )

    plt.xscale("log")
    plt.xlabel("Reference coverage of true positives (rho)")
    plt.ylabel("Expected observed precision ceiling")
    plt.title("Partial-Label Precision Ceiling Under Coverage Uncertainty")
    plt.grid(alpha=0.25, which="both")
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_simulation_summary(
    simulation_summary: pd.DataFrame,
    theoretical_n: pd.DataFrame,
    n_tests_sim: int,
    output_path: Path,
) -> None:
    """Plot synthetic TPR/FDR curves and theoretical n* landmarks."""
    gaussian = simulation_summary[simulation_summary["scenario"] == "gaussian_mean"]
    if gaussian.empty:
        raise RuntimeError("Expected gaussian_mean scenario rows for plotting.")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharex=True)

    for family, frame in gaussian.groupby("signal_family"):
        frame = frame.sort_values("n_cells")
        axes[0].plot(frame["n_cells"], frame["tpr_mean"], marker="o", label=family)
        axes[0].fill_between(
            frame["n_cells"],
            frame["tpr_p05"],
            frame["tpr_p95"],
            alpha=0.15,
        )

        axes[1].plot(frame["n_cells"], frame["fdr_mean"], marker="o", label=family)
        axes[1].fill_between(
            frame["n_cells"],
            frame["fdr_p05"],
            frame["fdr_p95"],
            alpha=0.15,
        )

    targets = theoretical_n[theoretical_n["m_tests"] == n_tests_sim]
    for row in targets.itertuples(index=False):
        axes[0].axvline(row.required_n, linestyle="--", alpha=0.25)

    axes[0].set_ylabel("True positive rate")
    axes[0].set_xlabel("Cells")
    axes[0].set_title("TPR vs Cells")
    axes[0].grid(alpha=0.25)

    axes[1].set_ylabel("False discovery rate")
    axes[1].set_xlabel("Cells")
    axes[1].set_title("FDR vs Cells")
    axes[1].grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("Synthetic Validation: Theory-Calibrated Detectability")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def build_headline_summary(
    inventory: pd.DataFrame,
    evaluation: pd.DataFrame,
    sample_grid: pd.DataFrame,
    simulation_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Create compact headline table for report writing and quick sanity checks."""
    rows: list[dict[str, float | int | str]] = []

    raw = inventory[inventory["dataset_kind"] == "raw_tissue"]
    perturb = inventory[inventory["dataset_kind"] == "perturbation"]
    rows.append(
        {
            "finding": "raw_cells_range",
            "value": f"{int(raw['n_cells'].min())}-{int(raw['n_cells'].max())}",
            "detail": "Range across tissue-scale raw datasets",
        }
    )
    rows.append(
        {
            "finding": "perturb_cells_range",
            "value": f"{int(perturb['n_cells'].min())}-{int(perturb['n_cells'].max())}",
            "detail": "Range across perturbation datasets",
        }
    )

    eval_nonnull = evaluation.dropna(subset=["precision"])
    top_precision = eval_nonnull.sort_values("precision", ascending=False).iloc[0]
    rows.append(
        {
            "finding": "max_observed_precision",
            "value": float(top_precision["precision"]),
            "detail": (
                f"{top_precision['method']} on {top_precision['reference']} "
                f"({top_precision['table_label']})"
            ),
        }
    )

    sample_target = sample_grid[sample_grid["m_tests"] == int(2_503_651_332)]
    for row in sample_target.itertuples(index=False):
        rows.append(
            {
                "finding": f"required_n_{row.signal_family}_m2p5b",
                "value": int(row.required_n),
                "detail": "Bonferroni-calibrated n* at m=2.503B tests",
            }
        )

    gaussian = simulation_summary[simulation_summary["scenario"] == "gaussian_mean"]
    for family in gaussian["signal_family"].unique():
        family_frame = gaussian[gaussian["signal_family"] == family].sort_values("n_cells")
        reached = family_frame[family_frame["tpr_mean"] >= 0.8]
        n_reached = int(reached.iloc[0]["n_cells"]) if not reached.empty else "not_reached"
        rows.append(
            {
                "finding": f"sim_tpr80_{family}",
                "value": n_reached,
                "detail": "Smallest n_cells with mean TPR >= 0.8 (gaussian_mean)",
            }
        )

    return pd.DataFrame(rows)


def build_tail_inflation_complexity(
    families: list[SignalFamily],
    scenarios: list[SimulationScenario],
    alpha: float,
    power: float,
    m_tests: int,
) -> pd.DataFrame:
    """Compute sample complexity at simulation m_tests with scenario tail inflation."""
    rows: list[dict[str, float | int | str]] = []
    for scenario in scenarios:
        for family in families:
            rows.append(
                {
                    "scenario": scenario.name,
                    "signal_family": family.name,
                    "tail_inflation": scenario.tail_inflation,
                    "m_tests": int(m_tests),
                    "required_n": sample_complexity(
                        effect_size=family.effect_size,
                        alpha=alpha,
                        power=power,
                        m_tests=m_tests,
                        tail_inflation=scenario.tail_inflation,
                    ),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["scenario", "signal_family"]
    ).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run identifiability-bounds study for Idea 04.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Family-wise alpha used in sample-complexity formulas.",
    )
    parser.add_argument(
        "--power",
        type=float,
        default=0.8,
        help="Target statistical power used in sample-complexity formulas.",
    )
    parser.add_argument(
        "--q-level",
        type=float,
        default=0.1,
        help="Target FDR (BH q) used in synthetic validation.",
    )
    parser.add_argument(
        "--sim-tests",
        type=int,
        default=30000,
        help="Number of candidate edges used in synthetic validation.",
    )
    parser.add_argument(
        "--sim-edge-rate",
        type=float,
        default=3e-4,
        help="True-edge prevalence used in synthetic validation.",
    )
    parser.add_argument(
        "--sim-replicates",
        type=int,
        default=80,
        help="Replicates per simulation grid point.",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=3000,
        help="Bootstrap draws for effect-size CI.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    project_root = Path(__file__).resolve().parents[1]
    outputs_tables = project_root / "outputs/tables"
    outputs_figures = project_root / "outputs/figures"
    outputs_tables.mkdir(parents=True, exist_ok=True)
    outputs_figures.mkdir(parents=True, exist_ok=True)

    inventory = collect_dataset_inventory(repo_root)
    inventory.to_csv(outputs_tables / "dataset_inventory.csv", index=False)

    evaluation = load_evaluation_tables(repo_root)
    evaluation.to_csv(outputs_tables / "evaluation_bounds_summary.csv", index=False)

    calibration = calibrate_effect_sizes(
        repo_root=repo_root,
        seed=args.seed,
        n_boot=args.bootstrap,
    )
    calibration.to_csv(outputs_tables / "effect_size_calibration.csv", index=False)

    families = select_signal_families(calibration)

    m_tests_values = sorted(
        {
            int(args.sim_tests),
            23064006,
            24408540,
            2503651332,
            *[int(value) for value in evaluation["candidate_edges"].dropna().astype(int).unique()],
        }
    )
    sample_grid = build_sample_complexity_grid(
        families=families,
        m_tests_values=m_tests_values,
        alpha=args.alpha,
        power=args.power,
    )
    sample_grid.to_csv(outputs_tables / "sample_complexity_grid.csv", index=False)

    coverage_values = np.logspace(-4, 0, num=80)
    precision_ceiling_grid = build_precision_ceiling_grid(
        evaluation=evaluation,
        coverage_values=coverage_values,
    )
    precision_ceiling_grid.to_csv(
        outputs_tables / "precision_ceiling_grid.csv", index=False
    )

    scenarios = [
        SimulationScenario(
            name="gaussian_mean",
            noise_model="gaussian",
            tail_inflation=1.0,
        ),
        SimulationScenario(
            name="student_t_mean",
            noise_model="student_t",
            tail_inflation=1.4,
        ),
        SimulationScenario(
            name="student_t_winsorized",
            noise_model="student_t",
            tail_inflation=1.15,
        ),
    ]

    simulation_summary, simulation_raw = run_simulation_grid(
        families=families,
        scenarios=scenarios,
        n_cells_grid=[20, 40, 60, 80, 120, 180, 260, 360, 500],
        n_tests=args.sim_tests,
        true_edge_rate=args.sim_edge_rate,
        q_level=args.q_level,
        replicates=args.sim_replicates,
        seed=args.seed,
    )
    simulation_summary.to_csv(outputs_tables / "simulation_summary.csv", index=False)
    simulation_raw.to_csv(outputs_tables / "simulation_raw.csv", index=False)

    tail_inflation_complexity = build_tail_inflation_complexity(
        families=families,
        scenarios=scenarios,
        alpha=args.alpha,
        power=args.power,
        m_tests=args.sim_tests,
    )
    tail_inflation_complexity.to_csv(
        outputs_tables / "tail_inflation_sample_complexity.csv", index=False
    )

    profiles = select_precision_ceiling_profiles(evaluation)
    profiles.to_csv(outputs_tables / "precision_ceiling_profiles.csv", index=False)

    headlines = build_headline_summary(
        inventory=inventory,
        evaluation=evaluation,
        sample_grid=sample_grid,
        simulation_summary=simulation_summary,
    )
    headlines.to_csv(outputs_tables / "headline_results.csv", index=False)

    plot_sample_complexity(
        sample_grid=sample_grid,
        output_path=outputs_figures / "sample_complexity_vs_candidate_size.png",
    )
    plot_precision_ceilings(
        precision_ceiling_grid=precision_ceiling_grid,
        profiles=profiles,
        output_path=outputs_figures / "precision_ceiling_vs_coverage.png",
    )
    plot_simulation_summary(
        simulation_summary=simulation_summary,
        theoretical_n=sample_grid,
        n_tests_sim=args.sim_tests,
        output_path=outputs_figures / "synthetic_validation_tpr_fdr.png",
    )

    print("Identifiability bounds study complete.")
    print(f"Tables: {outputs_tables}")
    print(f"Figures: {outputs_figures}")


if __name__ == "__main__":
    main()
