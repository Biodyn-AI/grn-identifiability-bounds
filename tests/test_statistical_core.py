from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from statistical_core import (  # noqa: E402
    aggregate_unique_seed_edges,
    benjamini_hochberg_qvalues,
    hedges_correction_one_sample,
    permute_labels_within_groups,
    required_cells_for_paired_effect,
    source_matched_overlap_test,
)
from verify_results import verify  # noqa: E402


def test_paired_cell_requirement_has_correct_unit_and_monotonicity() -> None:
    assert required_cells_for_paired_effect(1.7973666803811603, 225) == 7
    assert required_cells_for_paired_effect(0.20654148887907467, 225) == 482
    assert required_cells_for_paired_effect(0.2, 12_000) > required_cells_for_paired_effect(0.2, 225)
    assert required_cells_for_paired_effect(0.2, 225, tail_inflation=1.5) > required_cells_for_paired_effect(0.2, 225)


def test_hedges_correction_is_small_sample_conservative() -> None:
    values = hedges_correction_one_sample(np.array([3, 8, 1000]))
    assert np.all((values > 0) & (values < 1))
    assert np.all(np.diff(values) > 0)


def test_grouped_permutation_preserves_each_source_prevalence() -> None:
    labels = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    groups = np.array(["A", "A", "A", "B", "B", "B", "B", "B"])
    permuted = permute_labels_within_groups(labels, groups, np.random.default_rng(42))
    for group in np.unique(groups):
        assert labels[groups == group].sum() == permuted[groups == group].sum()


def test_seed_aggregation_does_not_double_count_relaxed_rows() -> None:
    rows = []
    for seed in [42, 43]:
        for mode, causal in [("strict", 1.0), ("relaxed", 100.0)]:
            rows.append(
                {
                    "seed": seed,
                    "source": "TF1",
                    "target": "G1",
                    "run_mode": mode,
                    "attention_mean_score": 1.0,
                    "causal_mean_abs_score": causal,
                    "invariance_score": 2.0,
                    "label_dorothea": 1,
                    "label_trrust": 0,
                }
            )
    aggregated = aggregate_unique_seed_edges(pd.DataFrame(rows))
    assert len(aggregated) == 1
    assert aggregated.iloc[0]["support_runs"] == 2
    assert aggregated.iloc[0]["causal_mean_abs_score"] == 1.0


def test_source_matched_null_preserves_top_source_composition() -> None:
    candidate_pairs = [
        ("A", "a1"),
        ("A", "a2"),
        ("A", "a3"),
        ("B", "b1"),
        ("B", "b2"),
    ]
    top_pairs = [("A", "a1"), ("A", "a2"), ("B", "b1")]
    observed, null_mean, _, p_value, _ = source_matched_overlap_test(
        top_pairs=top_pairs,
        candidate_pairs=candidate_pairs,
        candidate_sources=[source for source, _ in candidate_pairs],
        reference_edges={("A", "a1"), ("B", "b2")},
        permutations=500,
        rng=np.random.default_rng(7),
    )
    assert observed == 1
    assert 0 <= null_mean <= 3
    assert 0 < p_value <= 1


def test_bh_qvalues_are_valid_and_monotone_when_ranked() -> None:
    p_values = np.array([0.04, 0.001, 0.03, 0.5])
    q_values = benjamini_hochberg_qvalues(p_values)
    assert np.all((q_values >= 0) & (q_values <= 1))
    order = np.argsort(p_values)
    assert np.all(np.diff(q_values[order]) >= 0)


def test_released_headline_results() -> None:
    summary = verify(ROOT / "data" / "derived")
    assert summary["unique_edges"] == 225
    assert summary["perturbation_significant"] == 0
