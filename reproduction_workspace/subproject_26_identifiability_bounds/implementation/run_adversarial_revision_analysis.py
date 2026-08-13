"""Generate corrected analyses and publication figures for the final paper.

This pass separates three estimands that earlier drafts conflated:
1. cell-level detectability of a model intervention effect;
2. edge-level concordance with incomplete curated references; and
3. biological validation against perturbation-derived labels.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


SCORE_COLUMNS = {
    "attention": "attention_mean_score",
    "causal": "causal_mean_abs_score",
    "invariance": "invariance_score",
}
SCORE_COLORS = {
    "attention": "#0072B2",
    "causal": "#D55E00",
    "invariance": "#009E73",
}


def required_cells_for_paired_effect(
    standardized_effect: float,
    n_tests: int,
    alpha: float = 0.05,
    power: float = 0.8,
    tail_inflation: float = 1.0,
) -> int:
    """Approximate cells needed to detect one paired model-output shift.

    The standardized effect is the mean within-cell intervention difference
    divided by its across-cell standard deviation. Bonferroni controls the
    family-wise error rate over ``n_tests`` two-sided edge tests. The returned
    unit is independent cells for one edge, not edge observations.
    """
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
    """Small-sample correction for a one-sample standardized mean."""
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


def causal_score_paths(repo_root: Path) -> list[tuple[int, str, Path]]:
    """Return the 20 available seed-by-environment causal score files."""
    environments = ["kidney", "lung", "immune", "external_lung"]
    paths: list[tuple[int, str, Path]] = []
    for seed in [42, 43, 44, 46, 146]:
        for environment in environments:
            if seed == 42:
                relative = Path(
                    f"single_cell_mechinterp/outputs/invariant_causal_edges/"
                    f"{environment}/causal/causal_scores.tsv"
                )
            else:
                relative = Path(
                    f"single_cell_mechinterp/outputs/invariant_causal_edges/"
                    f"multiseed/seed_{seed}/{environment}/causal/causal_scores.tsv"
                )
            paths.append((seed, environment, repo_root / relative))
    return paths


def collect_cell_level_effects(repo_root: Path, min_cells: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect and aggregate cell-level model-intervention effect sizes."""
    frames: list[pd.DataFrame] = []
    for seed, environment, path in causal_score_paths(repo_root):
        if not path.exists():
            continue
        frame = pd.read_csv(path, sep="\t")
        if "intervention" in frame.columns:
            frame = frame[frame["intervention"].astype(str) == "ablation"].copy()
        frame = frame[
            (frame["n_cells"].astype(float) >= min_cells)
            & (frame["effect_std"].astype(float) > 0)
        ].copy()
        if frame.empty:
            continue
        frame["standardized_effect_raw"] = (
            frame["effect_mean"].astype(float).abs() / frame["effect_std"].astype(float)
        )
        frame["hedges_correction"] = hedges_correction_one_sample(
            frame["n_cells"].to_numpy(dtype=float)
        )
        frame["standardized_effect_corrected"] = (
            frame["standardized_effect_raw"] * frame["hedges_correction"]
        )
        frame["seed"] = seed
        frame["environment"] = environment
        frames.append(
            frame[
                [
                    "source",
                    "target",
                    "seed",
                    "environment",
                    "effect_mean",
                    "effect_std",
                    "n_cells",
                    "standardized_effect_raw",
                    "hedges_correction",
                    "standardized_effect_corrected",
                ]
            ]
        )

    if not frames:
        raise RuntimeError("No cell-level causal score files were found")
    raw = pd.concat(frames, ignore_index=True)
    raw = raw[np.isfinite(raw["standardized_effect_corrected"])].copy()
    aggregated = (
        raw.groupby(["source", "target", "environment"], as_index=False)
        .agg(
            standardized_effect_corrected=("standardized_effect_corrected", "median"),
            standardized_effect_raw=("standardized_effect_raw", "median"),
            median_n_cells=("n_cells", "median"),
            support_runs=("seed", "nunique"),
        )
        .reset_index(drop=True)
    )
    return raw, aggregated


def summarize_cell_effects(aggregated: pd.DataFrame) -> pd.DataFrame:
    """Summarize corrected effect sizes overall and by environment."""
    rows: list[dict[str, float | int | str]] = []
    for scope, frame in [("pooled", aggregated), *list(aggregated.groupby("environment"))]:
        values = frame["standardized_effect_corrected"].to_numpy(dtype=float)
        rows.append(
            {
                "scope": str(scope),
                "n_edge_environments": int(len(frame)),
                "n_unique_edges": int(frame[["source", "target"]].drop_duplicates().shape[0]),
                "effect_q05": float(np.quantile(values, 0.05)),
                "effect_q10": float(np.quantile(values, 0.10)),
                "effect_q25": float(np.quantile(values, 0.25)),
                "effect_median": float(np.median(values)),
                "effect_q75": float(np.quantile(values, 0.75)),
                "effect_q90": float(np.quantile(values, 0.90)),
                "effect_q95": float(np.quantile(values, 0.95)),
            }
        )
    return pd.DataFrame(rows)


def build_cell_requirement_table(effect_summary: pd.DataFrame) -> pd.DataFrame:
    """Build idealized paired-cell requirements from pooled effect quantiles."""
    pooled = effect_summary[effect_summary["scope"] == "pooled"].iloc[0]
    effect_specs = {
        "q05": float(pooled["effect_q05"]),
        "q10": float(pooled["effect_q10"]),
        "q25": float(pooled["effect_q25"]),
        "median": float(pooled["effect_median"]),
    }
    rows: list[dict[str, float | int | str]] = []
    for effect_quantile, effect in effect_specs.items():
        for n_tests in [225, 12_000, 23_064_006, 2_503_651_332]:
            for tail_inflation in [1.0, 1.5]:
                rows.append(
                    {
                        "effect_quantile": effect_quantile,
                        "standardized_effect_corrected": effect,
                        "n_tests": n_tests,
                        "alpha_fwer": 0.05,
                        "power": 0.8,
                        "tail_inflation": tail_inflation,
                        "required_independent_cells_per_edge": required_cells_for_paired_effect(
                            standardized_effect=effect,
                            n_tests=n_tests,
                            alpha=0.05,
                            power=0.8,
                            tail_inflation=tail_inflation,
                        ),
                    }
                )
    return pd.DataFrame(rows)


def safe_aupr(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(average_precision_score(labels, scores))


def safe_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def repeated_grouped_curation_models(
    edge_features: pd.DataFrame,
    repeats: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure how predictably each curated reference covers union-listed edges."""
    union = edge_features[edge_features["label_union"] == 1].copy()
    task_specs = {
        "DoRothEA membership": {
            "target": "label_dorothea",
            "other_reference": ["trrust_edge_count", "trrust_pmid_count"],
        },
        "TRRUST membership": {
            "target": "label_trrust",
            "other_reference": ["dorothea_edge_count", "dorothea_conf_best"],
        },
    }
    score_features = list(SCORE_COLUMNS.values())
    topology_features = ["source_hub_degree", "target_hub_degree"]
    rows: list[dict[str, float | int | str]] = []

    for task_name, task in task_specs.items():
        target = str(task["target"])
        feature_sets = {
            "scores": score_features,
            "topology": topology_features,
            "other reference": list(task["other_reference"]),
            "scores + topology": score_features + topology_features,
            "all": score_features + topology_features + list(task["other_reference"]),
        }
        labels = union[target].to_numpy(dtype=int)
        groups = union["source_norm"].astype(str).to_numpy()

        for repeat in range(repeats):
            splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=repeat)
            for feature_set, columns in feature_sets.items():
                matrix = union[columns].fillna(0.0).to_numpy(dtype=float)
                probabilities = np.full(len(union), np.nan, dtype=float)
                valid_repeat = True
                for train_idx, test_idx in splitter.split(matrix, labels, groups=groups):
                    if len(np.unique(labels[train_idx])) < 2:
                        valid_repeat = False
                        break
                    scaler = StandardScaler()
                    train = scaler.fit_transform(matrix[train_idx])
                    test = scaler.transform(matrix[test_idx])
                    model = LogisticRegression(
                        penalty="l2",
                        C=1.0,
                        solver="liblinear",
                        max_iter=2000,
                        random_state=repeat,
                    )
                    model.fit(train, labels[train_idx])
                    probabilities[test_idx] = model.predict_proba(test)[:, 1]
                if not valid_repeat or np.isnan(probabilities).any():
                    continue
                rows.append(
                    {
                        "task": task_name,
                        "feature_set": feature_set,
                        "repeat": repeat,
                        "n_edges": int(len(union)),
                        "n_sources": int(union["source_norm"].nunique()),
                        "prevalence": float(labels.mean()),
                        "aupr_oof": safe_aupr(labels, probabilities),
                        "auroc_oof": safe_auroc(labels, probabilities),
                        "cv_scheme": "5-fold stratified-group by source",
                    }
                )

    repeated = pd.DataFrame(rows)
    summary = (
        repeated.groupby(["task", "feature_set"], as_index=False)
        .agg(
            n_edges=("n_edges", "first"),
            n_sources=("n_sources", "first"),
            prevalence=("prevalence", "first"),
            repeats=("repeat", "nunique"),
            aupr_oof_mean=("aupr_oof", "mean"),
            aupr_oof_min=("aupr_oof", "min"),
            aupr_oof_max=("aupr_oof", "max"),
            auroc_oof_mean=("auroc_oof", "mean"),
            auroc_oof_min=("auroc_oof", "min"),
            auroc_oof_max=("auroc_oof", "max"),
        )
        .reset_index(drop=True)
    )
    return repeated, summary


def plot_construct_separation(
    calibration: pd.DataFrame,
    cell_effects: pd.DataFrame,
    output_path: Path,
) -> None:
    """Contrast edge/reference separation with cell-level intervention effects."""
    union = calibration[calibration["label_set"] == "union"].copy()
    union["score_type"] = pd.Categorical(
        union["score_type"], categories=["attention", "causal", "invariance"], ordered=True
    )
    union = union.sort_values("score_type")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    ax = axes[0]
    y = np.arange(len(union))
    for idx, row in enumerate(union.itertuples(index=False)):
        color = SCORE_COLORS[str(row.score_type)]
        ax.errorbar(
            row.cohen_d,
            idx,
            xerr=[
                [row.cohen_d - row.cohen_d_source_cluster_ci_low],
                [row.cohen_d_source_cluster_ci_high - row.cohen_d],
            ],
            fmt="o",
            color=color,
            capsize=4,
            markersize=7,
        )
    ax.axvline(0, color="#333333", linewidth=1, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels([str(value).capitalize() for value in union["score_type"]])
    ax.set_xlabel("Cohen's d: union-listed vs unlisted edges")
    ax.set_title("A  Reference concordance is weak")
    ax.grid(axis="x", alpha=0.2)

    ax = axes[1]
    order = ["kidney", "lung", "immune", "external_lung"]
    labels = ["Kidney", "Lung", "Immune", "External lung"]
    values = [
        cell_effects.loc[
            cell_effects["environment"] == environment,
            "standardized_effect_corrected",
        ].to_numpy(dtype=float)
        for environment in order
    ]
    box = ax.boxplot(values, tick_labels=labels, showfliers=False, patch_artist=True)
    for patch in box["boxes"]:
        patch.set_facecolor("#56B4E9")
        patch.set_alpha(0.65)
    ax.set_yscale("log")
    ax.set_ylabel("Bias-corrected within-cell intervention effect")
    ax.set_title("B  Model effects can be detectable")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", which="both", alpha=0.2)

    fig.suptitle("Detecting a model response is not identifying a regulatory edge", fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=320, bbox_inches="tight")
    plt.close(fig)


def plot_reference_and_perturbation_audit(
    cross_reference: pd.DataFrame,
    cross_hub: pd.DataFrame,
    perturbation: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot source-aware reference concordance and perturbation checks."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    task_order = [
        "predict_dorothea_given_not_trrust",
        "predict_trrust_given_not_dorothea",
    ]
    task_titles = ["DoRothEA among non-TRRUST", "TRRUST among non-DoRothEA"]
    for axis_idx, (task, title) in enumerate(zip(task_order, task_titles)):
        ax = axes[axis_idx]
        task_frame = cross_reference[cross_reference["task"] == task].copy()
        task_frame["score_family"] = pd.Categorical(
            task_frame["score_family"],
            categories=["attention", "causal", "invariance"],
            ordered=True,
        )
        task_frame = task_frame.sort_values("score_family")
        hub = cross_hub[
            (cross_hub["task"] == task) & (cross_hub["predictor"] == "hub_source")
        ].iloc[0]
        prevalence = float(task_frame.iloc[0]["n_pos"] / task_frame.iloc[0]["n_edges"])
        x = np.arange(3)
        bars = ax.bar(
            x,
            task_frame["obs_aupr"],
            color=[SCORE_COLORS[str(value)] for value in task_frame["score_family"]],
            width=0.68,
        )
        ax.axhline(prevalence, color="#777777", linestyle=":", label="prevalence")
        ax.axhline(float(hub["aupr"]), color="#222222", linestyle="--", label="source hub")
        for bar, q_value in zip(bars, task_frame["perm_aupr_q_value_bh"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.018,
                f"q={q_value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(["Attention", "Causal", "Invariance"], rotation=18)
        ax.set_ylabel("AUPR")
        ax.set_ylim(0, min(1.0, max(0.85, float(hub["aupr"]) + 0.12)))
        ax.set_title(chr(ord("A") + axis_idx) + "  " + title)
        ax.grid(axis="y", alpha=0.2)
        if axis_idx == 0:
            ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[2]
    perturbation = perturbation.copy()
    dataset_order = ["adamson", "dixit_13d", "dixit_7d"]
    offsets = {"attention": -0.22, "causal": 0.0, "invariance": 0.22}
    for family in ["attention", "causal", "invariance"]:
        family_frame = perturbation[perturbation["score_family"] == family].set_index("dataset")
        x = np.arange(len(dataset_order)) + offsets[family]
        lift = [
            float(family_frame.loc[dataset, "aupr"] - family_frame.loc[dataset, "label_prevalence"])
            for dataset in dataset_order
        ]
        ax.scatter(x, lift, s=58, color=SCORE_COLORS[family], label=family.capitalize(), zorder=3)
    ax.axhline(0, color="#333333", linewidth=1, linestyle="--")
    ax.set_xticks(np.arange(len(dataset_order)))
    ax.set_xticklabels(["Adamson", "Dixit 13 d", "Dixit 7 d"], rotation=18)
    ax.set_ylabel("AUPR minus label prevalence")
    ax.set_title("C  Perturbation checks do not survive BH")
    maximum_lift = float(
        np.max(perturbation["aupr"].to_numpy(dtype=float) - perturbation["label_prevalence"].to_numpy(dtype=float))
    )
    ax.set_ylim(-0.02, maximum_lift + 0.12)
    minimum_q = float(perturbation["perm_aupr_q_value_bh"].min())
    ax.text(
        0.97,
        0.92,
        f"all BH q >= {minimum_q:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.9},
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    fig.suptitle("Source structure and multiplicity change the validation conclusion", fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=320, bbox_inches="tight")
    plt.close(fig)


def plot_curation_and_cell_requirements(
    curation: pd.DataFrame,
    requirements: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot structured curation and idealized cell requirements."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax = axes[0]
    feature_order = ["scores", "topology", "other reference", "scores + topology", "all"]
    task_colors = {"DoRothEA membership": "#0072B2", "TRRUST membership": "#D55E00"}
    x = np.arange(len(feature_order))
    for task_idx, task in enumerate(["DoRothEA membership", "TRRUST membership"]):
        task_frame = curation[curation["task"] == task].set_index("feature_set")
        offset = -0.18 if task_idx == 0 else 0.18
        means = [float(task_frame.loc[name, "aupr_oof_mean"]) for name in feature_order]
        lows = [float(task_frame.loc[name, "aupr_oof_min"]) for name in feature_order]
        highs = [float(task_frame.loc[name, "aupr_oof_max"]) for name in feature_order]
        ax.errorbar(
            x + offset,
            means,
            yerr=[np.array(means) - np.array(lows), np.array(highs) - np.array(means)],
            fmt="o",
            capsize=3,
            color=task_colors[task],
            label=task,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(feature_order, rotation=24, ha="right")
    ax.set_ylabel("Out-of-fold AUPR")
    ax.set_title("A  Reference membership is structured")
    for task, color in task_colors.items():
        prevalence = float(curation.loc[curation["task"] == task, "prevalence"].iloc[0])
        ax.axhline(prevalence, color=color, linestyle=":", alpha=0.45, linewidth=1.2)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    main = requirements[requirements["tail_inflation"] == 1.0].copy()
    styles = {"q05": "-", "q10": "--", "q25": "-.", "median": ":"}
    for quantile in ["q05", "q10", "q25", "median"]:
        frame = main[main["effect_quantile"] == quantile].sort_values("n_tests")
        effect = float(frame.iloc[0]["standardized_effect_corrected"])
        ax.plot(
            frame["n_tests"],
            frame["required_independent_cells_per_edge"],
            marker="o",
            linestyle=styles[quantile],
            label=f"{quantile}, g={effect:.2f}",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of simultaneous edge tests")
    ax.set_ylabel("Idealized independent cells per edge")
    ax.set_title("B  Detecting model effects has a defined cell unit")
    ax.grid(which="both", alpha=0.2)
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Curation uncertainty, not only sampling error, limits edge claims", fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=320, bbox_inches="tight")
    plt.close(fig)


def build_main_evidence_table(
    calibration: pd.DataFrame,
    cross_reference: pd.DataFrame,
    perturbation: pd.DataFrame,
    cell_state: pd.DataFrame,
    pathway: pd.DataFrame,
) -> pd.DataFrame:
    """Create a compact claim-to-evidence table for the manuscript."""
    union = calibration[calibration["label_set"] == "union"].copy()
    significant_cross = cross_reference[cross_reference["perm_aupr_q_value_bh"] < 0.05]
    significant_perturb = perturbation[perturbation["perm_aupr_q_value_bh"] < 0.05]
    significant_state = cell_state[cell_state["perm_q_value_bh"] < 0.05]
    significant_pathway = pathway[pathway["perm_q_value_bh_source_matched"] < 0.05]
    rows = [
        {
            "analysis": "Union-reference score separation",
            "result": "; ".join(
                f"{row.score_type}: d={row.cohen_d:.3f}, cluster CI [{row.cohen_d_source_cluster_ci_low:.3f}, {row.cohen_d_source_cluster_ci_high:.3f}]"
                for row in union.itertuples(index=False)
            ),
            "claim_grade": "No robust separation",
        },
        {
            "analysis": "Conditional cross-reference concordance",
            "result": f"{len(significant_cross)}/6 AUPR tests have BH q<0.05",
            "claim_grade": "Limited, task-asymmetric concordance",
        },
        {
            "analysis": "Perturbation validation",
            "result": f"{len(significant_perturb)}/9 AUPR tests have BH q<0.05",
            "claim_grade": "No multiplicity-corrected support",
        },
        {
            "analysis": "Cell-state enrichment",
            "result": f"{len(significant_state)}/{len(cell_state)} tests have BH q<0.05",
            "claim_grade": "No corrected biological support",
        },
        {
            "analysis": "Source-matched pathway enrichment",
            "result": f"{len(significant_pathway)}/{len(pathway)} tested terms have BH q<0.05",
            "claim_grade": "No corrected pathway support",
        },
    ]
    return pd.DataFrame(rows)


def generate_figures_from_tables(tables: Path, figures: Path) -> None:
    """Regenerate the final figures from the released derived tables."""
    calibration = pd.read_csv(tables / "expanded_effect_size_calibration.csv")
    aggregated_effects = pd.read_csv(tables / "cell_level_intervention_effects_aggregated.csv")
    cross_reference = pd.read_csv(tables / "cross_reference_permutation_validation.csv")
    cross_hub = pd.read_csv(tables / "cross_reference_hub_baseline.csv")
    perturbation = pd.read_csv(tables / "perturbation_validation_metrics.csv")
    curation_summary = pd.read_csv(tables / "curation_structure_model_ablation.csv")
    requirements = pd.read_csv(tables / "paired_cell_requirement_scenarios.csv")

    figures.mkdir(parents=True, exist_ok=True)
    plot_construct_separation(
        calibration,
        aggregated_effects,
        figures / "final_construct_separation.png",
    )
    plot_reference_and_perturbation_audit(
        cross_reference,
        cross_hub,
        perturbation,
        figures / "final_reference_perturbation_audit.png",
    )
    plot_curation_and_cell_requirements(
        curation_summary,
        requirements,
        figures / "final_curation_cell_requirements.png",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Regenerate figures from existing derived tables without reading upstream model artifacts.",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        help="Derived-table directory (default: <project>/outputs/tables).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        help="Figure output directory (default: <project>/outputs/figures).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    repo_root = project_root.parent
    tables = args.tables_dir or project_root / "outputs" / "tables"
    figures = args.figures_dir or project_root / "outputs" / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    if args.figures_only:
        generate_figures_from_tables(tables, figures)
        print(f"Regenerated final paper figures in {figures}")
        return

    raw_effects, aggregated_effects = collect_cell_level_effects(repo_root)
    effect_summary = summarize_cell_effects(aggregated_effects)
    requirements = build_cell_requirement_table(effect_summary)
    raw_effects.to_csv(tables / "cell_level_intervention_effects_raw.csv", index=False)
    aggregated_effects.to_csv(tables / "cell_level_intervention_effects_aggregated.csv", index=False)
    effect_summary.to_csv(tables / "cell_level_intervention_effect_summary.csv", index=False)
    requirements.to_csv(tables / "paired_cell_requirement_scenarios.csv", index=False)

    edge_features = pd.read_csv(tables / "empirical_non_mar_edge_features.csv")
    curation_repeated, curation_summary = repeated_grouped_curation_models(edge_features)
    curation_repeated.to_csv(tables / "curation_structure_model_repeats.csv", index=False)
    curation_summary.to_csv(tables / "curation_structure_model_ablation.csv", index=False)

    calibration = pd.read_csv(tables / "expanded_effect_size_calibration.csv")
    cross_reference = pd.read_csv(tables / "cross_reference_permutation_validation.csv")
    cross_hub = pd.read_csv(tables / "cross_reference_hub_baseline.csv")
    perturbation = pd.read_csv(tables / "perturbation_validation_metrics.csv")
    cell_state = pd.read_csv(tables / "targeted_perturbation_cell_state_enrichment.csv")
    pathway = pd.read_csv(tables / "targeted_perturbation_target_go_source_matched_null.csv")

    evidence = build_main_evidence_table(
        calibration,
        cross_reference,
        perturbation,
        cell_state,
        pathway,
    )
    evidence.to_csv(tables / "final_main_evidence_summary.csv", index=False)

    generate_figures_from_tables(tables, figures)

    print(f"Wrote corrected revision tables to {tables}")
    print(f"Wrote final paper figures to {figures}")


if __name__ == "__main__":
    main()
