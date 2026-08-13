"""Fail-fast verification of the released paper tables and headline claims."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_table(tables: Path, name: str) -> pd.DataFrame:
    path = tables / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing required table: {path}")
    return pd.read_csv(path)


def verify(tables: Path) -> dict[str, int | float]:
    calibration = load_table(tables, "expanded_effect_size_calibration.csv")
    edges = load_table(tables, "expanded_calibration_edges_aggregated.csv")
    cross = load_table(tables, "cross_reference_permutation_validation.csv")
    perturbation = load_table(tables, "perturbation_validation_metrics.csv")
    top_k = load_table(tables, "perturbation_validation_topk_enrichment.csv")
    cell_state = load_table(tables, "targeted_perturbation_cell_state_enrichment.csv")
    pathway = load_table(tables, "targeted_perturbation_target_go_source_matched_null.csv")
    effects = load_table(tables, "cell_level_intervention_effect_summary.csv")
    requirements = load_table(tables, "paired_cell_requirement_scenarios.csv")
    curation = load_table(tables, "curation_structure_model_ablation.csv")

    union = calibration[calibration["label_set"] == "union"].copy()
    assert len(union) == 3
    assert np.all(union["cohen_d_source_cluster_ci_low"] < 0)
    assert np.all(union["cohen_d_source_cluster_ci_high"] > 0)
    assert len(edges) == 225
    assert edges["source"].nunique() == 65
    assert int(edges["label_union"].sum()) == 133

    cross_significant = int((cross["perm_aupr_q_value_bh"] < 0.05).sum())
    perturbation_significant = int((perturbation["perm_aupr_q_value_bh"] < 0.05).sum())
    top_k_significant = int((top_k["perm_q_value_bh"] < 0.05).sum())
    cell_state_significant = int((cell_state["perm_q_value_bh"] < 0.05).sum())
    pathway_significant = int((pathway["perm_q_value_bh_source_matched"] < 0.05).sum())
    assert cross_significant == 2
    assert perturbation_significant == 0
    assert top_k_significant == 0
    assert cell_state_significant == 0
    assert pathway_significant == 0
    assert len(pathway) == 250

    pooled = effects[effects["scope"] == "pooled"].iloc[0]
    assert int(pooled["n_edge_environments"]) == 1032
    assert int(pooled["n_unique_edges"]) == 419
    assert np.isclose(float(pooled["effect_median"]), 1.7973666803811603)

    ideal = requirements[requirements["tail_inflation"] == 1.0]
    q05_225 = ideal[(ideal["effect_quantile"] == "q05") & (ideal["n_tests"] == 225)]
    median_225 = ideal[(ideal["effect_quantile"] == "median") & (ideal["n_tests"] == 225)]
    assert int(q05_225.iloc[0]["required_independent_cells_per_edge"]) == 482
    assert int(median_225.iloc[0]["required_independent_cells_per_edge"]) == 7

    score_rows = curation[curation["feature_set"] == "scores"].set_index("task")
    topology_rows = curation[curation["feature_set"] == "topology"].set_index("task")
    for task in ["DoRothEA membership", "TRRUST membership"]:
        assert topology_rows.loc[task, "aupr_oof_mean"] > score_rows.loc[task, "aupr_oof_mean"]

    return {
        "unique_edges": len(edges),
        "source_clusters": edges["source"].nunique(),
        "cross_reference_significant": cross_significant,
        "perturbation_significant": perturbation_significant,
        "top_k_significant": top_k_significant,
        "cell_state_significant": cell_state_significant,
        "pathway_significant": pathway_significant,
        "cell_effect_estimates": int(pooled["n_edge_environments"]),
        "median_cell_effect": float(pooled["effect_median"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "derived",
    )
    args = parser.parse_args()
    summary = verify(args.tables_dir)
    print("Released results verified:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
