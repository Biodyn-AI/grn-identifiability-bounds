#!/usr/bin/env python3
"""Run targeted additional analyses for submission-readiness gap closure.

This script complements the main identifiability-bounds pipeline with three analyses:
1. Prevalence sensitivity: how TPR/FDR and required cells shift with true-edge sparsity.
2. BH-threshold sensitivity: stability across q in {0.05, 0.10, 0.20}.
3. Null negative controls: no-signal runs to check spurious discovery behavior.

The study is lightweight and reuses calibrated effect sizes from the core pipeline.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass(frozen=True)
class SignalFamily:
    """Signal family with calibrated standardized effect size."""

    name: str
    effect_size: float


@dataclass(frozen=True)
class Scenario:
    """Stylized score-noise scenario represented through tail inflation."""

    name: str
    tail_inflation: float


def benjamini_hochberg_mask(p_values: np.ndarray, q_level: float) -> np.ndarray:
    """Return BH-selected discoveries at target FDR level q_level."""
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
    """Convert z-scores to two-sided p-values using the erfc identity.

    For Z ~ N(0,1), two-sided p-value is 2 * sf(|z|).
    """
    return 2.0 * norm.sf(np.abs(z_scores))


def simulate_replicate(
    rng: np.random.Generator,
    n_tests: int,
    n_cells: int,
    true_edge_rate: float,
    effect_size: float,
    q_level: float,
    tail_inflation: float,
) -> tuple[float, float, int, int]:
    """Simulate one replicate under sparse two-group z-statistic model."""
    true_mask = rng.random(n_tests) < true_edge_rate
    edge_sign = rng.choice([-1.0, 1.0], size=n_tests)

    signal_shift = 0.0
    if effect_size > 0.0:
        signal_shift = effect_size * math.sqrt(n_cells) / tail_inflation

    z_scores = rng.normal(loc=0.0, scale=1.0, size=n_tests)
    if signal_shift > 0.0:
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


def load_signal_families(calibration_path: Path) -> list[SignalFamily]:
    """Load calibrated effect sizes from the main study output."""
    calibration = pd.read_csv(calibration_path)
    anchors = calibration[calibration["label_set"] == "union"]
    if anchors.empty:
        raise RuntimeError("Missing union calibration rows in effect_size_calibration.csv")

    rows: list[SignalFamily] = []
    for score_type, family_name in [
        ("attention", "attention_like"),
        ("causal", "intervention_like"),
        ("invariance", "invariance_like"),
    ]:
        subset = anchors[anchors["score_type"] == score_type]
        if subset.empty:
            raise RuntimeError(f"Missing calibration for score_type={score_type}")
        effect_size = float(subset.iloc[0]["abs_cohen_d"])
        rows.append(SignalFamily(name=family_name, effect_size=max(effect_size, 1e-6)))

    return rows


def run_sensitivity_grid(
    families: list[SignalFamily],
    scenarios: list[Scenario],
    n_cells_grid: list[int],
    n_tests: int,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run prevalence and q-level sensitivity sweeps."""
    rng = np.random.default_rng(seed)

    sensitivity_configs: list[dict[str, float | str]] = []

    # Sweep A: prevalence sensitivity at fixed q=0.10.
    for prevalence in [1e-4, 3e-4, 1e-3]:
        sensitivity_configs.append(
            {
                "sweep": "prevalence",
                "true_edge_rate": prevalence,
                "q_level": 0.10,
            }
        )

    # Sweep B: BH threshold sensitivity at fixed prevalence=3e-4.
    for q_level in [0.05, 0.10, 0.20]:
        sensitivity_configs.append(
            {
                "sweep": "bh_q",
                "true_edge_rate": 3e-4,
                "q_level": q_level,
            }
        )

    raw_rows: list[dict[str, float | int | str]] = []
    for config in sensitivity_configs:
        for scenario in scenarios:
            for family in families:
                for n_cells in n_cells_grid:
                    for replicate in range(replicates):
                        tpr, fdr, selected, positives = simulate_replicate(
                            rng=rng,
                            n_tests=n_tests,
                            n_cells=n_cells,
                            true_edge_rate=float(config["true_edge_rate"]),
                            effect_size=family.effect_size,
                            q_level=float(config["q_level"]),
                            tail_inflation=scenario.tail_inflation,
                        )
                        raw_rows.append(
                            {
                                "sweep": config["sweep"],
                                "scenario": scenario.name,
                                "signal_family": family.name,
                                "true_edge_rate": float(config["true_edge_rate"]),
                                "q_level": float(config["q_level"]),
                                "n_cells": n_cells,
                                "replicate": replicate,
                                "tpr": tpr,
                                "fdr": fdr,
                                "selected_edges": selected,
                                "true_edges_realized": positives,
                            }
                        )

    raw = pd.DataFrame(raw_rows)

    summary = (
        raw.groupby(
            [
                "sweep",
                "scenario",
                "signal_family",
                "true_edge_rate",
                "q_level",
                "n_cells",
            ],
            as_index=False,
        )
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
        .sort_values(
            [
                "sweep",
                "scenario",
                "signal_family",
                "true_edge_rate",
                "q_level",
                "n_cells",
            ]
        )
        .reset_index(drop=True)
    )

    # Compute n_cells threshold for mean TPR >= 0.8 per configuration.
    threshold_rows: list[dict[str, float | int | str]] = []
    grouped = summary.groupby(
        ["sweep", "scenario", "signal_family", "true_edge_rate", "q_level"]
    )
    for keys, frame in grouped:
        frame = frame.sort_values("n_cells")
        reached = frame[frame["tpr_mean"] >= 0.8]
        threshold_rows.append(
            {
                "sweep": keys[0],
                "scenario": keys[1],
                "signal_family": keys[2],
                "true_edge_rate": keys[3],
                "q_level": keys[4],
                "n_cells_tpr80": int(reached.iloc[0]["n_cells"]) if not reached.empty else np.nan,
                "fdr_at_max_cells": float(frame.iloc[-1]["fdr_mean"]),
            }
        )

    thresholds = pd.DataFrame(threshold_rows).sort_values(
        ["sweep", "scenario", "signal_family", "true_edge_rate", "q_level"]
    )

    return summary, thresholds


def run_null_controls(
    scenarios: list[Scenario],
    n_cells_grid: list[int],
    n_tests: int,
    q_levels: list[float],
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    """Run no-signal negative controls (effect_size=0) for calibration sanity."""
    rng = np.random.default_rng(seed + 17)
    rows: list[dict[str, float | int | str]] = []

    for scenario in scenarios:
        for q_level in q_levels:
            for n_cells in n_cells_grid:
                selected_values: list[int] = []
                for _ in range(replicates):
                    _, _, selected, _ = simulate_replicate(
                        rng=rng,
                        n_tests=n_tests,
                        n_cells=n_cells,
                        true_edge_rate=0.0,
                        effect_size=0.0,
                        q_level=q_level,
                        tail_inflation=scenario.tail_inflation,
                    )
                    selected_values.append(selected)

                selected_array = np.array(selected_values)
                rows.append(
                    {
                        "scenario": scenario.name,
                        "q_level": q_level,
                        "n_cells": n_cells,
                        "selected_mean": float(selected_array.mean()),
                        "selected_p95": float(np.quantile(selected_array, 0.95)),
                        "any_discovery_rate": float((selected_array > 0).mean()),
                        "null_discovery_rate": float(selected_array.mean() / n_tests),
                    }
                )

    return pd.DataFrame(rows).sort_values(["scenario", "q_level", "n_cells"]).reset_index(
        drop=True
    )


def plot_tpr80_thresholds(thresholds: pd.DataFrame, output_path: Path) -> None:
    """Plot TPR>=0.8 cell requirements for prevalence sensitivity (q=0.10)."""
    subset = thresholds[thresholds["sweep"] == "prevalence"].copy()
    if subset.empty:
        return

    # Focus plot on attention/intervention families for readability.
    subset = subset[subset["signal_family"].isin(["attention_like", "intervention_like"])]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8), sharey=True)
    scenario_order = ["gaussian_mean", "student_t_winsorized", "student_t_mean"]
    prevalence_order = sorted(subset["true_edge_rate"].unique())
    x = np.arange(len(prevalence_order))
    width = 0.32

    for ax, scenario in zip(axes, scenario_order):
        frame = subset[subset["scenario"] == scenario]
        for idx, family in enumerate(["attention_like", "intervention_like"]):
            fam = frame[frame["signal_family"] == family].sort_values("true_edge_rate")
            values = fam["n_cells_tpr80"].to_numpy(dtype=float)
            ax.bar(x + (idx - 0.5) * width, values, width=width, label=family)

        ax.set_title(scenario)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{p:.0e}" for p in prevalence_order])
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Cells for TPR >= 0.8")
    for ax in axes:
        ax.set_xlabel("True-edge prevalence")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", frameon=False)
    fig.suptitle("Prevalence Sensitivity of Detectability (q = 0.10)")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.9])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_null_controls(null_controls: pd.DataFrame, output_path: Path) -> None:
    """Plot null-control selection rate as a sanity check against spurious discoveries."""
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8), sharey=True)
    scenario_order = ["gaussian_mean", "student_t_winsorized", "student_t_mean"]

    for ax, scenario in zip(axes, scenario_order):
        frame = null_controls[null_controls["scenario"] == scenario]
        for q_level, q_frame in frame.groupby("q_level"):
            q_frame = q_frame.sort_values("n_cells")
            ax.plot(
                q_frame["n_cells"],
                q_frame["null_discovery_rate"],
                marker="o",
                linewidth=1.8,
                label=f"q={q_level:.2f}",
            )

        ax.set_title(scenario)
        ax.set_xlabel("Cells")
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Null discovery fraction")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", frameon=False)
    fig.suptitle("Negative Control: No-Signal Discovery Rate")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.9])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run submission-gap analyses for identifiability bounds project.",
    )
    parser.add_argument("--n-tests", type=int, default=10000)
    parser.add_argument("--replicates", type=int, default=50)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]
    outputs_tables = project_root / "outputs/tables"
    outputs_figures = project_root / "outputs/figures"
    outputs_tables.mkdir(parents=True, exist_ok=True)
    outputs_figures.mkdir(parents=True, exist_ok=True)

    families = load_signal_families(outputs_tables / "effect_size_calibration.csv")
    scenarios = [
        Scenario(name="gaussian_mean", tail_inflation=1.0),
        Scenario(name="student_t_winsorized", tail_inflation=1.15),
        Scenario(name="student_t_mean", tail_inflation=1.4),
    ]

    n_cells_grid = [20, 40, 60, 80, 120, 180, 260, 360]

    sensitivity_summary, thresholds = run_sensitivity_grid(
        families=families,
        scenarios=scenarios,
        n_cells_grid=n_cells_grid,
        n_tests=args.n_tests,
        replicates=args.replicates,
        seed=args.seed,
    )
    sensitivity_summary.to_csv(outputs_tables / "submission_gap_sensitivity_summary.csv", index=False)
    thresholds.to_csv(outputs_tables / "submission_gap_tpr80_thresholds.csv", index=False)

    null_controls = run_null_controls(
        scenarios=scenarios,
        n_cells_grid=n_cells_grid,
        n_tests=args.n_tests,
        q_levels=[0.05, 0.10, 0.20],
        replicates=args.replicates,
        seed=args.seed,
    )
    null_controls.to_csv(outputs_tables / "submission_gap_null_controls.csv", index=False)

    plot_tpr80_thresholds(
        thresholds=thresholds,
        output_path=outputs_figures / "submission_gap_tpr80_thresholds.png",
    )
    plot_null_controls(
        null_controls=null_controls,
        output_path=outputs_figures / "submission_gap_null_controls.png",
    )

    print("Submission-gap analyses complete.")
    print(f"Tables: {outputs_tables}")
    print(f"Figures: {outputs_figures}")


if __name__ == "__main__":
    main()
