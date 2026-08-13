#!/usr/bin/env python3
"""Resolve next-step blockers for subproject 26.

This script adds targeted follow-ups:
1. Expanded overlap-rich perturbation cohorts (including Shifrut-targeted panels).
2. Larger-set pathway and immune cell-state enrichment analyses.
3. Source-matched pathway null calibration for GO enrichment specificity.
4. Empirical non-MAR proxy modeling from DoRothEA/TRRUST curation metadata.
5. Propensity-reweighted precision profiles under empirical missingness proxies.
"""

from __future__ import annotations

import argparse
import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import hypergeom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class TargetedCohort:
    cohort: str
    causal_scores_candidates: tuple[str, ...]
    perturb_metrics_path: str
    perturb_edges_path: str
    perturb_sources_path: str
    gene_universe_path: str


def normalize_symbol(symbol: str | None) -> str:
    """Normalize gene symbols to uppercase canonical tokens."""
    if symbol is None:
        return ""
    token = str(symbol).strip().replace(" ", "").replace("\t", "").strip(".").upper()
    if token in {"", "NAN", "NONE", "NA"}:
        return ""
    if token.startswith("ENSG") and "." in token:
        token = token.split(".", 1)[0]
    return token


def split_aliases(value: str) -> list[str]:
    """Split alias strings encoded with commas/pipes."""
    if not value:
        return []
    return [item.strip() for item in value.replace("|", ",").split(",") if item and item.strip()]


def load_hgnc_alias_map(path: Path) -> dict[str, str]:
    """Load HGNC alias map."""
    if not path.exists():
        return {}
    frame = pd.read_csv(path, sep="\t", dtype=str)
    symbol_col = None
    for candidate in ("Approved symbol", "approved_symbol", "symbol", "hgnc_symbol"):
        if candidate in frame.columns:
            symbol_col = candidate
            break
    if symbol_col is None:
        return {}
    alias_cols = [c for c in ("Alias symbols", "Previous symbols", "alias_symbol", "prev_symbol") if c in frame.columns]
    mapping: dict[str, str] = {}
    for _, row in frame.iterrows():
        approved = normalize_symbol(row.get(symbol_col))
        if not approved:
            continue
        mapping.setdefault(approved, approved)
        for alias_col in alias_cols:
            value = row.get(alias_col)
            if not isinstance(value, str) or not value:
                continue
            for alias in split_aliases(value):
                alias_norm = normalize_symbol(alias)
                if alias_norm:
                    mapping.setdefault(alias_norm, approved)
    return mapping


def canonical_symbol(symbol: str | None, alias_map: dict[str, str]) -> str:
    """Map symbol to canonical HGNC symbol when available."""
    norm = normalize_symbol(symbol)
    if not norm:
        return ""
    return alias_map.get(norm, norm)


def resolve_first_existing_path(repo_root: Path, candidates: tuple[str, ...]) -> Path | None:
    """Resolve the first existing path from ordered candidates."""
    for candidate in candidates:
        path = repo_root / candidate
        if path.exists():
            return path
    return None


def extract_adata_gene_symbols(adata: sc.AnnData, alias_map: dict[str, str]) -> list[str]:
    """Extract canonical gene symbols from feature metadata with safe fallbacks.

    For heterogeneous AnnData inputs, symbols can live in:
    - `var["feature_name"]` (common in raw count matrices with Ensembl var_names),
    - `var["gene_name"]`,
    - `var_names` itself.
    """
    feature_names = None
    if "feature_name" in adata.var.columns:
        feature_names = adata.var["feature_name"].astype(str).to_numpy()

    gene_names = None
    if "gene_name" in adata.var.columns:
        gene_names = adata.var["gene_name"].astype(str).to_numpy()

    var_names = np.asarray([str(value) for value in adata.var_names], dtype=object)

    symbols: list[str] = []
    for idx in range(int(adata.n_vars)):
        candidates: list[str] = []
        if feature_names is not None:
            candidates.append(str(feature_names[idx]))
        if gene_names is not None:
            candidates.append(str(gene_names[idx]))
        candidates.append(str(var_names[idx]))

        canonical = ""
        for raw in candidates:
            canonical = canonical_symbol(raw, alias_map)
            if canonical:
                break
        symbols.append(canonical)
    return symbols


def load_gene_universe(path: Path, alias_map: dict[str, str]) -> set[str]:
    """Load canonical gene universe for a perturbation cohort dataset."""
    if not path.exists():
        return set()
    adata = sc.read_h5ad(path, backed="r")
    try:
        symbols = extract_adata_gene_symbols(adata=adata, alias_map=alias_map)
        return {symbol for symbol in symbols if symbol}
    finally:
        if getattr(adata, "isbacked", False):
            adata.file.close()


def bh_qvalues(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg adjusted q-values."""
    if p_values.size == 0:
        return np.array([], dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    m = float(len(ranked))
    adjusted = np.empty_like(ranked, dtype=float)
    running = 1.0
    for idx in range(len(ranked) - 1, -1, -1):
        rank = float(idx + 1)
        value = ranked[idx] * m / rank
        running = min(running, value)
        adjusted[idx] = running
    q = np.empty_like(adjusted)
    q[order] = np.clip(adjusted, 0.0, 1.0)
    return q


def permute_labels_within_groups(
    labels: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Permute labels while preserving each source's positive count."""
    permuted = labels.copy()
    for group in np.unique(groups):
        group_idx = np.flatnonzero(groups == group)
        permuted[group_idx] = rng.permutation(labels[group_idx])
    return permuted


def load_gene_to_go(repo_root: Path) -> dict[str, set[str]]:
    """Load normalized gene-to-GO mapping from perturbation resources."""
    gene2go_path = repo_root / "single_cell_mechinterp/data/perturb/gene2go_all.pkl"
    if not gene2go_path.exists():
        return {}
    with gene2go_path.open("rb") as handle:
        raw_gene_to_go = pickle.load(handle)
    if not isinstance(raw_gene_to_go, dict):
        return {}

    gene_to_go: dict[str, set[str]] = {}
    for gene, terms in raw_gene_to_go.items():
        gene_norm = normalize_symbol(str(gene))
        if not gene_norm:
            continue
        if isinstance(terms, (set, list, tuple)):
            normalized_terms = {str(term).strip() for term in terms if str(term).strip()}
            if normalized_terms:
                gene_to_go[gene_norm] = normalized_terms
    return gene_to_go


def enrich_go_terms(
    selected_genes: set[str],
    background_genes: set[str],
    gene_to_go: dict[str, set[str]],
    min_term_genes: int = 3,
) -> pd.DataFrame:
    """One-sided hypergeometric GO enrichment."""
    # Restrict the enrichment universe to genes that have at least one GO annotation.
    annotated_background = {
        gene
        for gene in background_genes
        if gene in gene_to_go and isinstance(gene_to_go.get(gene), set) and len(gene_to_go[gene]) > 0
    }
    selected = sorted({gene for gene in selected_genes if gene in annotated_background})
    background = sorted(annotated_background)
    if not selected or not background:
        return pd.DataFrame()

    selected_set = set(selected)
    N = len(background)
    n = len(selected)

    term_to_bg: dict[str, set[str]] = {}
    for gene in background:
        for term in gene_to_go.get(gene, set()):
            term_to_bg.setdefault(term, set()).add(gene)

    rows: list[dict[str, float | int | str]] = []
    for term, genes_with_term in term_to_bg.items():
        K = len(genes_with_term)
        if K < min_term_genes:
            continue
        x = len(selected_set.intersection(genes_with_term))
        if x == 0:
            continue
        p_val = float(hypergeom.sf(x - 1, N, K, n))
        expected = (n * K) / float(N)
        rows.append(
            {
                "go_term": term,
                "selected_with_term": int(x),
                "selected_total": int(n),
                "background_with_term": int(K),
                "background_total": int(N),
                "expected_selected": float(expected),
                "fold_enrichment": float(x / max(expected, 1e-12)),
                "p_value": p_val,
            }
        )

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["q_value_bh"] = bh_qvalues(out["p_value"].to_numpy(dtype=float))
    return out.sort_values(["q_value_bh", "p_value", "fold_enrichment"], ascending=[True, True, False]).reset_index(drop=True)


def safe_aupr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Safe AUPR with class-degeneracy checks."""
    if y_true.size == 0:
        return float("nan")
    positives = int(y_true.sum())
    if positives == 0 or positives == int(y_true.size):
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Safe AUROC with class-degeneracy checks."""
    if y_true.size == 0:
        return float("nan")
    positives = int(y_true.sum())
    if positives == 0 or positives == int(y_true.size):
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def load_dorothea_metadata(path: Path, alias_map: dict[str, str]) -> pd.DataFrame:
    """Load DoRothEA metadata per edge."""
    table = pd.read_csv(path, sep="\t", dtype=str)
    if not {"source", "target"}.issubset(set(table.columns)):
        return pd.DataFrame(columns=["source_norm", "target_norm", "dorothea_edge_count", "dorothea_conf_best"])

    table["source_norm"] = table["source"].map(lambda x: canonical_symbol(x, alias_map))
    table["target_norm"] = table["target"].map(lambda x: canonical_symbol(x, alias_map))
    conf_map = {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1}
    if "confidence" in table.columns:
        table["conf_score"] = table["confidence"].map(lambda x: conf_map.get(str(x).strip().upper(), 0)).astype(int)
    else:
        table["conf_score"] = 0

    grouped = (
        table.groupby(["source_norm", "target_norm"], as_index=False)
        .agg(
            dorothea_edge_count=("source_norm", "size"),
            dorothea_conf_best=("conf_score", "max"),
        )
        .reset_index(drop=True)
    )
    return grouped


def load_trrust_metadata(path: Path, alias_map: dict[str, str]) -> pd.DataFrame:
    """Load TRRUST metadata per edge."""
    table = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["source", "target", "mode", "pmids"],
        dtype=str,
    )
    table["source_norm"] = table["source"].map(lambda x: canonical_symbol(x, alias_map))
    table["target_norm"] = table["target"].map(lambda x: canonical_symbol(x, alias_map))
    table["pmid_count"] = table["pmids"].fillna("").map(
        lambda value: len([token for token in str(value).replace(",", ";").split(";") if token.strip()])
    )
    grouped = (
        table.groupby(["source_norm", "target_norm"], as_index=False)
        .agg(
            trrust_edge_count=("source_norm", "size"),
            trrust_pmid_count=("pmid_count", "sum"),
        )
        .reset_index(drop=True)
    )
    return grouped


def load_targeted_cohorts(
    repo_root: Path,
    alias_map: dict[str, str],
    permutations: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, set[str]]]:
    """Load targeted perturbation cohorts for expanded-overlap validation."""
    rng = np.random.default_rng(seed)
    cohorts = [
        TargetedCohort(
            cohort="adamson_submission",
            causal_scores_candidates=(
                "single_cell_mechinterp/outputs/causal_adamson_submission/causal_scores.tsv",
            ),
            perturb_metrics_path="single_cell_mechinterp/outputs/perturb_validation/adamson_submission/perturbation_metrics.tsv",
            perturb_edges_path="single_cell_mechinterp/outputs/perturb_validation/adamson_submission/perturbation_edges.tsv",
            perturb_sources_path="single_cell_mechinterp/outputs/perturb_validation/adamson_submission/perturbation_sources.tsv",
            gene_universe_path="single_cell_mechinterp/data/perturb/adamson/perturb_processed_symbols.h5ad",
        ),
        TargetedCohort(
            cohort="dixit_13d_submission",
            causal_scores_candidates=(
                "single_cell_mechinterp/outputs/causal_dixit_targets_submission/causal_scores.tsv",
            ),
            perturb_metrics_path="single_cell_mechinterp/outputs/perturb_validation/dixit_causal_dixit_targets_submission/perturbation_metrics.tsv",
            perturb_edges_path="single_cell_mechinterp/outputs/perturb_validation/dixit_causal_dixit_targets_submission/perturbation_edges.tsv",
            perturb_sources_path="single_cell_mechinterp/outputs/perturb_validation/dixit_causal_dixit_targets_submission/perturbation_sources.tsv",
            gene_universe_path="single_cell_mechinterp/data/perturb/dixit/perturb_processed_symbols.h5ad",
        ),
        TargetedCohort(
            cohort="dixit_7d_submission",
            causal_scores_candidates=(
                # Most runs score 7-day labels using the shared Dixit-targeted candidate edge universe.
                "single_cell_mechinterp/outputs/causal_dixit7_targets_submission/causal_scores.tsv",
                "single_cell_mechinterp/outputs/causal_dixit_targets_submission/causal_scores.tsv",
            ),
            perturb_metrics_path="single_cell_mechinterp/outputs/perturb_validation/dixit7_causal_dixit_targets_submission/perturbation_metrics.tsv",
            perturb_edges_path="single_cell_mechinterp/outputs/perturb_validation/dixit7_causal_dixit_targets_submission/perturbation_edges.tsv",
            perturb_sources_path="single_cell_mechinterp/outputs/perturb_validation/dixit7_causal_dixit_targets_submission/perturbation_sources.tsv",
            gene_universe_path="single_cell_mechinterp/data/perturb/dixit_7_days/perturb_processed_symbols.h5ad",
        ),
        TargetedCohort(
            cohort="shifrut_submission",
            causal_scores_candidates=(
                "single_cell_mechinterp/outputs/causal_shifrut_targets_submission/causal_scores.tsv",
            ),
            perturb_metrics_path="single_cell_mechinterp/outputs/perturb_validation/shifrut_causal_shifrut_targets_submission/perturbation_metrics.tsv",
            perturb_edges_path="single_cell_mechinterp/outputs/perturb_validation/shifrut_causal_shifrut_targets_submission/perturbation_edges.tsv",
            perturb_sources_path="single_cell_mechinterp/outputs/perturb_validation/shifrut_causal_shifrut_targets_submission/perturbation_sources.tsv",
            gene_universe_path="single_cell_mechinterp/data/perturb/shifrut/perturb_processed_symbols.h5ad",
        ),
    ]

    summary_rows: list[dict[str, float | int | str]] = []
    edge_rows: list[pd.DataFrame] = []
    background_by_cohort: dict[str, set[str]] = {}

    for cohort in cohorts:
        causal_path = resolve_first_existing_path(repo_root, cohort.causal_scores_candidates)
        if causal_path is None:
            continue
        causal = pd.read_csv(causal_path, sep="\t")
        if "intervention" in causal.columns:
            causal = causal[causal["intervention"].astype(str) == "ablation"].copy()
        causal["source_norm"] = causal["source"].map(lambda x: canonical_symbol(str(x), alias_map))
        causal["target_norm"] = causal["target"].map(lambda x: canonical_symbol(str(x), alias_map))
        causal["effect_abs"] = causal["effect_mean"].astype(float).abs()

        perturb_edges_path = repo_root / cohort.perturb_edges_path
        perturb_edge_set: set[tuple[str, str]] = set()
        if perturb_edges_path.exists():
            perturb_edges = pd.read_csv(perturb_edges_path, sep="\t")
            perturb_edges["source_norm"] = perturb_edges["source"].map(lambda x: canonical_symbol(str(x), alias_map))
            perturb_edges["target_norm"] = perturb_edges["target"].map(lambda x: canonical_symbol(str(x), alias_map))
            perturb_edge_set = {
                (str(source), str(target))
                for source, target in perturb_edges[["source_norm", "target_norm"]].itertuples(index=False, name=None)
                if str(source) and str(target) and str(source) not in {"NAN", "NONE", "NA"} and str(target) not in {"NAN", "NONE", "NA"}
            }

        if perturb_edge_set:
            causal["label_perturbation"] = causal.apply(
                lambda row: int((row["source_norm"], row["target_norm"]) in perturb_edge_set),
                axis=1,
            )
        elif "label" in causal.columns:
            causal["label_perturbation"] = causal["label"].astype(int)
        else:
            causal["label_perturbation"] = 0

        n_pairs = int(len(causal))
        n_pos = int(causal["label_perturbation"].sum())
        prevalence = float(n_pos / max(1, n_pairs))
        aupr = safe_aupr(
            causal["label_perturbation"].to_numpy(dtype=int),
            causal["effect_abs"].to_numpy(dtype=float),
        )
        auroc = safe_auroc(
            causal["label_perturbation"].to_numpy(dtype=int),
            causal["effect_abs"].to_numpy(dtype=float),
        )
        precision_lift = float(aupr / max(prevalence, 1e-12)) if not math.isnan(aupr) else float("nan")

        labels = causal["label_perturbation"].to_numpy(dtype=int)
        effects = causal["effect_abs"].to_numpy(dtype=float)
        groups = causal["source_norm"].astype(str).to_numpy()
        source_stratified_perm_p = float("nan")
        if n_pos > 0 and n_pos < n_pairs:
            null_aupr = np.array(
                [
                    safe_aupr(
                        permute_labels_within_groups(labels, groups, rng),
                        effects,
                    )
                    for _ in range(permutations)
                ],
                dtype=float,
            )
            null_aupr = null_aupr[np.isfinite(null_aupr)]
            if null_aupr.size:
                source_stratified_perm_p = float(
                    (1 + np.sum(null_aupr >= aupr)) / (1 + null_aupr.size)
                )

        perturb_metrics = repo_root / cohort.perturb_metrics_path
        perm_p = float("nan")
        top_k_targets = np.nan
        n_sources = np.nan
        if perturb_metrics.exists():
            metric_frame = pd.read_csv(perturb_metrics, sep="\t")
            if not metric_frame.empty:
                row = metric_frame.iloc[0]
                perm_p = float(row.get("perm_p_value", np.nan))
                top_k_targets = float(row.get("top_k_targets", np.nan))
                n_sources = float(row.get("n_sources", np.nan))

        n_reference_edges = np.nan
        if perturb_edges_path.exists():
            n_reference_edges = float(len(pd.read_csv(perturb_edges_path, sep="\t")))

        background_genes = load_gene_universe(repo_root / cohort.gene_universe_path, alias_map=alias_map)
        background_by_cohort[cohort.cohort] = background_genes

        summary_rows.append(
            {
                "cohort": cohort.cohort,
                "n_pairs": n_pairs,
                "n_pos": n_pos,
                "label_prevalence": prevalence,
                "aupr_effect_abs": aupr,
                "auroc_effect_abs": auroc,
                "precision_lift_vs_prevalence": precision_lift,
                "reported_global_perm_p_value": perm_p,
                "perm_p_value_source_stratified": source_stratified_perm_p,
                "n_sources": n_sources,
                "top_k_targets": top_k_targets,
                "n_reference_edges": n_reference_edges,
            }
        )

        edge_rows.append(
            causal[
                [
                    "source_norm",
                    "target_norm",
                    "label_perturbation",
                    "effect_mean",
                    "effect_std",
                    "effect_abs",
                    "n_cells",
                ]
            ].assign(cohort=cohort.cohort)
        )

    summary_columns = [
        "cohort",
        "n_pairs",
        "n_pos",
        "label_prevalence",
        "aupr_effect_abs",
        "auroc_effect_abs",
        "precision_lift_vs_prevalence",
        "reported_global_perm_p_value",
        "perm_p_value_source_stratified",
        "perm_q_value_bh_source_stratified",
        "n_sources",
        "top_k_targets",
        "n_reference_edges",
    ]
    summary = pd.DataFrame(summary_rows, columns=summary_columns)
    if not summary.empty:
        summary["perm_q_value_bh_source_stratified"] = bh_qvalues(
            summary["perm_p_value_source_stratified"].to_numpy(dtype=float)
        )
        summary = summary.sort_values("cohort").reset_index(drop=True)
    edges = pd.concat(edge_rows, ignore_index=True) if edge_rows else pd.DataFrame()
    if not edges.empty:
        edges = edges.sort_values(["cohort", "source_norm", "target_norm"]).reset_index(drop=True)
    return summary, edges, background_by_cohort


def compute_targeted_go_enrichment(
    repo_root: Path,
    targeted_edges: pd.DataFrame,
    background_by_cohort: dict[str, set[str]],
) -> pd.DataFrame:
    """Run GO enrichment on larger validated target sets from targeted cohorts."""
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
    if targeted_edges.empty:
        return pd.DataFrame(columns=output_columns)

    gene_to_go = load_gene_to_go(repo_root=repo_root)
    if not gene_to_go:
        return pd.DataFrame(columns=output_columns)

    rows: list[pd.DataFrame] = []
    scopes = ["pooled"] + sorted(targeted_edges["cohort"].unique())
    for scope in scopes:
        frame = targeted_edges if scope == "pooled" else targeted_edges[targeted_edges["cohort"] == scope]
        if frame.empty:
            continue
        if scope == "pooled":
            background = set().union(*background_by_cohort.values()) if background_by_cohort else set()
        else:
            background = set(background_by_cohort.get(scope, set()))
        if not background:
            background = {normalize_symbol(value) for value in frame["target_norm"].astype(str)}
        selected = {
            normalize_symbol(value)
            for value in frame.loc[frame["label_perturbation"] == 1, "target_norm"].astype(str)
        }
        enrichment = enrich_go_terms(
            selected_genes=selected,
            background_genes=background,
            gene_to_go=gene_to_go,
            min_term_genes=3,
        )
        if enrichment.empty:
            continue
        enrichment["scope"] = scope
        enrichment["n_selected_genes"] = int(len(selected))
        enrichment["n_background_genes"] = int(enrichment["background_total"].iloc[0])
        rows.append(enrichment)

    if not rows:
        return pd.DataFrame(columns=output_columns)
    return pd.concat(rows, ignore_index=True).sort_values(
        ["scope", "q_value_bh", "p_value", "fold_enrichment"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)[output_columns]


def compute_source_matched_go_null(
    repo_root: Path,
    targeted_edges: pd.DataFrame,
    background_by_cohort: dict[str, set[str]],
    permutations: int,
    seed: int,
    top_terms_per_scope: int,
) -> pd.DataFrame:
    """Calibrate GO hits against source-matched nulls.

    For each scope, this preserves the number of positive edges per source by
    sampling the same number of candidate targets from that source. This tests
    whether observed GO overlap exceeds what is expected from source composition.
    """
    output_columns = [
        "scope",
        "go_term",
        "term_rank_by_hypergeom",
        "selected_with_term",
        "selected_total",
        "background_with_term",
        "background_total",
        "expected_selected",
        "fold_enrichment",
        "hypergeom_p_value",
        "hypergeom_q_value_bh",
        "perm_overlap_mean_source_matched",
        "perm_overlap_p95_source_matched",
        "perm_p_value_source_matched",
        "perm_q_value_bh_source_matched",
        "null_selected_genes_mean",
        "null_selected_genes_p95",
    ]
    if targeted_edges.empty:
        return pd.DataFrame(columns=output_columns)
    gene_to_go = load_gene_to_go(repo_root=repo_root)
    if not gene_to_go:
        return pd.DataFrame(columns=output_columns)

    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []
    scopes = ["pooled"] + sorted(targeted_edges["cohort"].unique())
    for scope in scopes:
        frame = targeted_edges if scope == "pooled" else targeted_edges[targeted_edges["cohort"] == scope]
        if frame.empty:
            continue

        if scope == "pooled":
            background_raw = set().union(*background_by_cohort.values()) if background_by_cohort else set()
        else:
            background_raw = set(background_by_cohort.get(scope, set()))
        if not background_raw:
            background_raw = {normalize_symbol(value) for value in frame["target_norm"].astype(str)}

        annotated_background = {
            gene
            for gene in background_raw
            if gene in gene_to_go and isinstance(gene_to_go.get(gene), set) and len(gene_to_go[gene]) > 0
        }
        if len(annotated_background) < 10:
            continue

        scope_frame = frame.copy()
        scope_frame["source_norm"] = scope_frame["source_norm"].map(normalize_symbol)
        scope_frame["target_norm"] = scope_frame["target_norm"].map(normalize_symbol)
        scope_frame = scope_frame[
            scope_frame["source_norm"].astype(str).ne("")
            & scope_frame["target_norm"].isin(annotated_background)
        ].copy()
        if scope_frame.empty:
            continue
        scope_frame = scope_frame.drop_duplicates(subset=["source_norm", "target_norm"])

        positives = scope_frame[scope_frame["label_perturbation"] == 1].copy()
        if positives.empty:
            continue
        obs_selected = set(positives["target_norm"].tolist())
        if len(obs_selected) < 5:
            continue

        observed_enrichment = enrich_go_terms(
            selected_genes=obs_selected,
            background_genes=annotated_background,
            gene_to_go=gene_to_go,
            min_term_genes=3,
        )
        if observed_enrichment.empty:
            continue
        observed_enrichment = observed_enrichment.head(max(1, int(top_terms_per_scope))).copy()
        observed_enrichment["term_rank_by_hypergeom"] = np.arange(1, len(observed_enrichment) + 1, dtype=int)

        terms = observed_enrichment["go_term"].tolist()
        term_to_genes = {
            term: {
                gene
                for gene in annotated_background
                if term in gene_to_go.get(gene, set())
            }
            for term in terms
        }

        source_to_candidates: dict[str, np.ndarray] = {}
        for source, group in scope_frame.groupby("source_norm"):
            candidates = np.array(sorted(set(group["target_norm"].tolist())), dtype=object)
            if candidates.size > 0:
                source_to_candidates[source] = candidates

        source_pos_counts = positives.groupby("source_norm").size().to_dict()
        if not source_pos_counts:
            continue

        null_overlaps = np.zeros((int(permutations), len(terms)), dtype=float)
        null_selected_sizes = np.zeros(int(permutations), dtype=float)
        sources = sorted(source_pos_counts.keys())
        for perm_idx in range(int(permutations)):
            sampled_targets: set[str] = set()
            for source in sources:
                candidates = source_to_candidates.get(source)
                if candidates is None or candidates.size == 0:
                    continue
                sample_n = min(int(source_pos_counts.get(source, 0)), int(candidates.size))
                if sample_n <= 0:
                    continue
                sample_idx = rng.choice(candidates.size, size=sample_n, replace=False)
                sampled_targets.update(candidates[sample_idx].tolist())

            null_selected_sizes[perm_idx] = float(len(sampled_targets))
            if not sampled_targets:
                continue
            for term_idx, term in enumerate(terms):
                null_overlaps[perm_idx, term_idx] = float(len(sampled_targets.intersection(term_to_genes[term])))

        observed_lookup = observed_enrichment.set_index("go_term")
        for term_idx, term in enumerate(terms):
            obs = observed_lookup.loc[term]
            null_term = null_overlaps[:, term_idx]
            rows.append(
                {
                    "scope": scope,
                    "go_term": term,
                    "term_rank_by_hypergeom": int(obs["term_rank_by_hypergeom"]),
                    "selected_with_term": int(obs["selected_with_term"]),
                    "selected_total": int(obs["selected_total"]),
                    "background_with_term": int(obs["background_with_term"]),
                    "background_total": int(obs["background_total"]),
                    "expected_selected": float(obs["expected_selected"]),
                    "fold_enrichment": float(obs["fold_enrichment"]),
                    "hypergeom_p_value": float(obs["p_value"]),
                    "hypergeom_q_value_bh": float(obs["q_value_bh"]),
                    "perm_overlap_mean_source_matched": float(null_term.mean()),
                    "perm_overlap_p95_source_matched": float(np.quantile(null_term, 0.95)),
                    "perm_p_value_source_matched": float(
                        (1 + np.sum(null_term >= float(obs["selected_with_term"]))) / (int(permutations) + 1)
                    ),
                    "null_selected_genes_mean": float(null_selected_sizes.mean()),
                    "null_selected_genes_p95": float(np.quantile(null_selected_sizes, 0.95)),
                }
            )

    if not rows:
        return pd.DataFrame(columns=output_columns)
    result = pd.DataFrame(rows)
    result["perm_q_value_bh_source_matched"] = np.nan
    for scope, scope_idx in result.groupby("scope").groups.items():
        pvals = result.loc[scope_idx, "perm_p_value_source_matched"].to_numpy(dtype=float)
        result.loc[scope_idx, "perm_q_value_bh_source_matched"] = bh_qvalues(pvals)
    return result.sort_values(
        ["scope", "perm_q_value_bh_source_matched", "perm_p_value_source_matched", "term_rank_by_hypergeom"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)[output_columns]


def compute_tcell_marker_stats(
    repo_root: Path,
    genes_of_interest: set[str],
    alias_map: dict[str, str],
    top_n_markers: int,
) -> tuple[pd.DataFrame, set[str]]:
    """Build T-cell marker set from Tabula immune subset."""
    immune_path = repo_root / "single_cell_mechinterp/data/raw/tabula_sapiens_immune_subset_20000.h5ad"
    if not immune_path.exists() or not genes_of_interest:
        return pd.DataFrame(), set()

    adata = sc.read_h5ad(immune_path, backed="r")
    try:
        if "cell_type" not in adata.obs:
            return pd.DataFrame(), set()
        cell_types = adata.obs["cell_type"].astype(str)
        t_mask = cell_types.str.contains(
            r"T cell|thymocyte|regulatory T|CD4|CD8|NK T",
            case=False,
            regex=True,
        ).to_numpy()
        if int(t_mask.sum()) == 0 or int((~t_mask).sum()) == 0:
            return pd.DataFrame(), set()

        needed = {canonical_symbol(gene, alias_map) for gene in genes_of_interest}
        needed = {gene for gene in needed if gene}
        gene_to_idx: dict[str, int] = {}
        normalized_genes = extract_adata_gene_symbols(adata=adata, alias_map=alias_map)
        for idx, canonical in enumerate(normalized_genes):
            if canonical in needed and canonical not in gene_to_idx:
                gene_to_idx[canonical] = idx
        if not gene_to_idx:
            return pd.DataFrame(), set()

        genes = sorted(gene_to_idx.keys())
        idxs = [gene_to_idx[gene] for gene in genes]

        mean_t = adata[t_mask, idxs].X.mean(axis=0)
        mean_nt = adata[~t_mask, idxs].X.mean(axis=0)
        mean_t_arr = mean_t.A1 if hasattr(mean_t, "A1") else np.asarray(mean_t).ravel()
        mean_nt_arr = mean_nt.A1 if hasattr(mean_nt, "A1") else np.asarray(mean_nt).ravel()

        log_fc = np.log1p(np.maximum(mean_t_arr, 0.0)) - np.log1p(np.maximum(mean_nt_arr, 0.0))
        stats = pd.DataFrame(
            {
                "gene": genes,
                "mean_expr_t_cells": mean_t_arr,
                "mean_expr_non_t_cells": mean_nt_arr,
                "log1p_fc_t_vs_non_t": log_fc,
            }
        ).sort_values("log1p_fc_t_vs_non_t", ascending=False).reset_index(drop=True)

        marker_set = set(
            stats.loc[stats["log1p_fc_t_vs_non_t"] > 0.0, "gene"].head(top_n_markers).tolist()
        )
        return stats, marker_set
    finally:
        if getattr(adata, "isbacked", False):
            adata.file.close()


def cell_state_enrichment(
    targeted_edges: pd.DataFrame,
    marker_genes: set[str],
    permutations: int,
    seed: int,
) -> pd.DataFrame:
    """Test enrichment of perturbation-supported targets in T-cell marker genes."""
    output_columns = [
        "scope",
        "n_background",
        "n_selected",
        "n_marker_in_background",
        "observed_overlap",
        "expected_overlap",
        "fold_enrichment",
        "hypergeom_p_value",
        "perm_p_value",
        "null_overlap_mean",
        "null_overlap_p95",
    ]
    if targeted_edges.empty or not marker_genes:
        return pd.DataFrame(columns=output_columns)

    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []
    scopes = ["pooled"] + sorted(targeted_edges["cohort"].unique())
    for scope in scopes:
        frame = targeted_edges if scope == "pooled" else targeted_edges[targeted_edges["cohort"] == scope]
        if frame.empty:
            continue
        background = sorted(set(frame["target_norm"].astype(str)))
        selected = sorted(set(frame.loc[frame["label_perturbation"] == 1, "target_norm"].astype(str)))
        if len(background) < 10 or len(selected) < 5:
            continue

        bg_set = set(background)
        marker_in_bg = bg_set.intersection(marker_genes)
        N = len(background)
        n = len(selected)
        K = len(marker_in_bg)
        if K == 0:
            continue
        selected_overlap = len(set(selected).intersection(marker_in_bg))
        expected = (n * K) / float(N)
        fold = float(selected_overlap / max(expected, 1e-12))
        hyper_p = float(hypergeom.sf(selected_overlap - 1, N, K, n))

        bg_array = np.array(background, dtype=object)
        marker_mask = np.isin(bg_array, list(marker_in_bg))
        null = np.zeros(permutations, dtype=float)
        for idx in range(permutations):
            sampled_idx = rng.choice(N, size=n, replace=False)
            null[idx] = float(marker_mask[sampled_idx].sum())
        perm_p = float((1 + np.sum(null >= selected_overlap)) / (permutations + 1))

        rows.append(
            {
                "scope": scope,
                "n_background": int(N),
                "n_selected": int(n),
                "n_marker_in_background": int(K),
                "observed_overlap": int(selected_overlap),
                "expected_overlap": float(expected),
                "fold_enrichment": fold,
                "hypergeom_p_value": hyper_p,
                "perm_p_value": perm_p,
                "null_overlap_mean": float(null.mean()),
                "null_overlap_p95": float(np.quantile(null, 0.95)),
            }
        )

    result = pd.DataFrame(rows, columns=output_columns)
    if result.empty:
        return result
    result["perm_q_value_bh"] = bh_qvalues(result["perm_p_value"].to_numpy(dtype=float))
    result["hypergeom_q_value_bh"] = bh_qvalues(
        result["hypergeom_p_value"].to_numpy(dtype=float)
    )
    return result


def fit_empirical_missingness_models(
    repo_root: Path,
    edges: pd.DataFrame,
    alias_map: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit empirical non-MAR proxy models from reference metadata."""
    dorothea_meta = load_dorothea_metadata(
        repo_root / "single_cell_mechinterp/external/networks/dorothea_human.tsv",
        alias_map=alias_map,
    )
    trrust_meta = load_trrust_metadata(
        repo_root / "single_cell_mechinterp/external/networks/trrust_human.tsv",
        alias_map=alias_map,
    )

    feature_frame = edges.copy()
    feature_frame["source_norm"] = feature_frame["source"].map(lambda x: canonical_symbol(str(x), alias_map))
    feature_frame["target_norm"] = feature_frame["target"].map(lambda x: canonical_symbol(str(x), alias_map))
    feature_frame = feature_frame.merge(dorothea_meta, on=["source_norm", "target_norm"], how="left")
    feature_frame = feature_frame.merge(trrust_meta, on=["source_norm", "target_norm"], how="left")
    feature_frame["dorothea_edge_count"] = feature_frame["dorothea_edge_count"].fillna(0.0)
    feature_frame["dorothea_conf_best"] = feature_frame["dorothea_conf_best"].fillna(0.0)
    feature_frame["trrust_edge_count"] = feature_frame["trrust_edge_count"].fillna(0.0)
    feature_frame["trrust_pmid_count"] = feature_frame["trrust_pmid_count"].fillna(0.0)
    target_degree = feature_frame["target"].value_counts()
    feature_frame["target_hub_degree"] = feature_frame["target"].map(target_degree).astype(float)

    tasks = [
        {
            "task": "dorothea_given_union",
            "target_label": "label_dorothea",
            "propensity_col": "propensity_dorothea_given_union",
            "features": [
                "attention_mean_score",
                "causal_mean_abs_score",
                "invariance_score",
                "source_hub_degree",
                "target_hub_degree",
                "trrust_edge_count",
                "trrust_pmid_count",
            ],
        },
        {
            "task": "trrust_given_union",
            "target_label": "label_trrust",
            "propensity_col": "propensity_trrust_given_union",
            "features": [
                "attention_mean_score",
                "causal_mean_abs_score",
                "invariance_score",
                "source_hub_degree",
                "target_hub_degree",
                "dorothea_edge_count",
                "dorothea_conf_best",
            ],
        },
    ]

    summary_rows: list[dict[str, float | int | str]] = []
    coefficient_rows: list[dict[str, float | int | str]] = []
    decile_rows: list[dict[str, float | int | str]] = []
    feature_frame["propensity_dorothea_given_union"] = np.nan
    feature_frame["propensity_trrust_given_union"] = np.nan

    for task in tasks:
        subset = feature_frame[feature_frame["label_union"] == 1].copy()
        if subset.empty:
            continue
        target = task["target_label"]
        y = subset[target].to_numpy(dtype=int)
        if y.sum() == 0 or y.sum() == len(y):
            continue

        features = task["features"]
        X = subset[features].fillna(0.0).to_numpy(dtype=float)
        groups = subset["source_norm"].astype(str).to_numpy()
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        prob_oof = np.full(len(subset), np.nan, dtype=float)
        for train_idx, test_idx in splitter.split(X, y, groups=groups):
            scaler_fold = StandardScaler()
            X_train = scaler_fold.fit_transform(X[train_idx])
            X_test = scaler_fold.transform(X[test_idx])
            model_fold = LogisticRegression(
                penalty="l2",
                C=1.0,
                solver="liblinear",
                max_iter=2000,
                random_state=0,
            )
            model_fold.fit(X_train, y[train_idx])
            prob_oof[test_idx] = model_fold.predict_proba(X_test)[:, 1]
        if np.isnan(prob_oof).any():
            raise RuntimeError(f"Missing out-of-fold predictions for {task['task']}")

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = LogisticRegression(
            penalty="l2",
            C=1.0,
            solver="liblinear",
            max_iter=2000,
            random_state=0,
        )
        model.fit(X_scaled, y)
        prob_apparent = model.predict_proba(X_scaled)[:, 1]
        feature_frame.loc[subset.index, task["propensity_col"]] = prob_oof
        summary_rows.append(
            {
                "task": task["task"],
                "n_edges": int(len(subset)),
                "n_positive_labels": int(y.sum()),
                "label_prevalence": float(y.mean()),
                "model_auroc_oof": safe_auroc(y, prob_oof),
                "model_aupr_oof": safe_aupr(y, prob_oof),
                "model_auroc_apparent": safe_auroc(y, prob_apparent),
                "model_aupr_apparent": safe_aupr(y, prob_apparent),
                "cv_scheme": "5-fold stratified-group by source",
            }
        )
        for feature_name, coefficient in zip(features, model.coef_[0]):
            coefficient_rows.append(
                {
                    "task": task["task"],
                    "feature": feature_name,
                    "coefficient_standardized": float(coefficient),
                    "odds_ratio_per_sd": float(math.exp(coefficient)),
                }
            )

        for score_feature in ["attention_mean_score", "causal_mean_abs_score", "invariance_score"]:
            ranked = subset[[score_feature, target]].copy()
            ranked = ranked.sort_values(score_feature, ascending=False).reset_index(drop=True)
            ranked["decile"] = pd.qcut(
                ranked.index + 1,
                q=10,
                labels=False,
                duplicates="drop",
            ) + 1
            for decile, frame in ranked.groupby("decile"):
                decile_rows.append(
                    {
                        "task": task["task"],
                        "score_feature": score_feature,
                        "decile": int(decile),
                        "n_edges": int(len(frame)),
                        "mean_score": float(frame[score_feature].mean()),
                        "label_rate": float(frame[target].mean()),
                    }
                )

    summary = pd.DataFrame(summary_rows).sort_values("task").reset_index(drop=True)
    coefficients = pd.DataFrame(coefficient_rows).sort_values(["task", "feature"]).reset_index(drop=True)
    deciles = pd.DataFrame(decile_rows).sort_values(["task", "score_feature", "decile"]).reset_index(drop=True)
    return feature_frame, summary, coefficients, deciles


def compute_ipw_precision_profiles(
    feature_frame: pd.DataFrame,
    top_k_values: list[int],
    min_propensity: float,
) -> pd.DataFrame:
    """Estimate propensity-reweighted top-k precision under empirical missingness proxies."""
    output_columns = [
        "task",
        "score_feature",
        "top_k",
        "n_ranked_edges",
        "n_positive_in_top_k",
        "observed_precision",
        "ipw_precision_hajek",
        "delta_ipw_minus_observed",
        "mean_propensity_top_k",
        "ess_top_k",
    ]
    if feature_frame.empty:
        return pd.DataFrame(columns=output_columns)

    task_specs = [
        {
            "task": "dorothea_given_union",
            "target_label": "label_dorothea",
            "propensity_col": "propensity_dorothea_given_union",
        },
        {
            "task": "trrust_given_union",
            "target_label": "label_trrust",
            "propensity_col": "propensity_trrust_given_union",
        },
    ]
    score_features = ["attention_mean_score", "causal_mean_abs_score", "invariance_score"]

    rows: list[dict[str, float | int | str]] = []
    for spec in task_specs:
        subset = feature_frame[feature_frame["label_union"] == 1].copy()
        if subset.empty:
            continue
        target = spec["target_label"]
        propensity = spec["propensity_col"]
        if target not in subset.columns or propensity not in subset.columns:
            continue

        subset = subset.dropna(subset=[propensity]).copy()
        if subset.empty:
            continue
        y_all = subset[target].to_numpy(dtype=float)
        p_all = np.clip(subset[propensity].to_numpy(dtype=float), min_propensity, 1.0)
        if np.all(y_all == y_all[0]):
            continue

        for score_feature in score_features:
            if score_feature not in subset.columns:
                continue
            ranked = subset[[score_feature, target, propensity]].sort_values(score_feature, ascending=False).reset_index(drop=True)
            n_ranked = int(len(ranked))
            if n_ranked == 0:
                continue
            for top_k in top_k_values:
                k = min(int(top_k), n_ranked)
                if k <= 0:
                    continue
                top = ranked.head(k).copy()
                y = top[target].to_numpy(dtype=float)
                p = np.clip(top[propensity].to_numpy(dtype=float), min_propensity, 1.0)
                w = 1.0 / p
                observed = float(y.mean())
                weighted_numer = float(np.sum(w * y))
                weighted_denom = float(np.sum(w))
                ipw = float(weighted_numer / weighted_denom) if weighted_denom > 0.0 else float("nan")
                ess = float((weighted_denom ** 2) / np.sum(w ** 2)) if np.sum(w ** 2) > 0.0 else float("nan")
                rows.append(
                    {
                        "task": spec["task"],
                        "score_feature": score_feature,
                        "top_k": int(k),
                        "n_ranked_edges": n_ranked,
                        "n_positive_in_top_k": int(np.sum(y)),
                        "observed_precision": observed,
                        "ipw_precision_hajek": ipw,
                        "delta_ipw_minus_observed": float(ipw - observed),
                        "mean_propensity_top_k": float(np.mean(p)),
                        "ess_top_k": ess,
                    }
                )

    return pd.DataFrame(rows, columns=output_columns).sort_values(
        ["task", "score_feature", "top_k"],
        ascending=[True, True, True],
    ).reset_index(drop=True)


def plot_ipw_precision_shift(ipw_profiles: pd.DataFrame, output_path: Path, focus_top_k: int) -> None:
    """Plot observed vs propensity-reweighted precision at a focus top-k."""
    if ipw_profiles.empty:
        return
    plot_df = ipw_profiles[ipw_profiles["top_k"] == int(focus_top_k)].copy()
    if plot_df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), sharey=True)
    task_order = ["dorothea_given_union", "trrust_given_union"]
    score_order = ["attention_mean_score", "causal_mean_abs_score", "invariance_score"]
    score_labels = {
        "attention_mean_score": "attention",
        "causal_mean_abs_score": "causal",
        "invariance_score": "invariance",
    }
    for ax_idx, task in enumerate(task_order):
        ax = axes[ax_idx]
        task_frame = plot_df[plot_df["task"] == task].copy()
        if task_frame.empty:
            ax.set_axis_off()
            continue
        task_frame["score_feature"] = pd.Categorical(task_frame["score_feature"], categories=score_order, ordered=True)
        task_frame = task_frame.sort_values("score_feature")
        x = np.arange(len(task_frame))
        width = 0.36
        ax.bar(x - width / 2, task_frame["observed_precision"], width=width, label="observed", color="#4C72B0")
        ax.bar(x + width / 2, task_frame["ipw_precision_hajek"], width=width, label="IPW", color="#DD8452")
        ax.set_xticks(x)
        ax.set_xticklabels([score_labels.get(v, v) for v in task_frame["score_feature"]], rotation=15)
        ax.set_title(task.replace("_", " "))
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel(f"Precision at top-{int(focus_top_k)}")
    axes[1].legend(frameon=False)
    plt.suptitle("Observed vs Missingness-Reweighted Precision")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_targeted_cohort_precision_lift(summary: pd.DataFrame, output_path: Path) -> None:
    """Plot precision lift over prevalence for targeted cohorts."""
    if summary.empty:
        return
    plot_df = summary.sort_values("cohort")
    plt.figure(figsize=(8.0, 4.4))
    plt.bar(plot_df["cohort"], plot_df["precision_lift_vs_prevalence"], color="#4C72B0")
    plt.axhline(1.0, color="black", linewidth=1.0, linestyle="--")
    plt.xticks(rotation=20)
    plt.ylabel("AUPR / prevalence")
    plt.title("Targeted Cohort Precision Lift (Causal Effect Score)")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_cell_state_enrichment(cell_state: pd.DataFrame, output_path: Path) -> None:
    """Plot T-cell marker enrichment fold by cohort."""
    if cell_state.empty:
        return
    plot_df = cell_state[cell_state["scope"] != "pooled"].copy()
    if plot_df.empty:
        return
    plot_df = plot_df.sort_values("scope")
    plt.figure(figsize=(8.0, 4.4))
    plt.bar(plot_df["scope"], plot_df["fold_enrichment"], color="#55A868")
    plt.axhline(1.0, color="black", linewidth=1.0, linestyle="--")
    plt.xticks(rotation=20)
    plt.ylabel("Fold enrichment")
    plt.title("T-cell Marker Enrichment in Perturbation-Supported Targets")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run next-step blocker analyses for subproject 26.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--permutations", type=int, default=3000)
    parser.add_argument("--top-n-tcell-markers", type=int, default=2000)
    parser.add_argument("--go-source-matched-terms", type=int, default=50)
    parser.add_argument("--ipw-top-k", type=str, default="10,20,50,100")
    parser.add_argument("--ipw-min-propensity", type=float, default=0.05)
    parser.add_argument("--ipw-focus-top-k", type=int, default=20)
    return parser.parse_args()


def parse_top_k_values(raw: str) -> list[int]:
    """Parse comma-separated top-k values with dedup/sort safeguards."""
    values: list[int] = []
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value > 0:
            values.append(value)
    return sorted(set(values))


def main() -> None:
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    project_root = Path(__file__).resolve().parents[1]
    outputs_tables = project_root / "outputs/tables"
    outputs_figures = project_root / "outputs/figures"
    outputs_tables.mkdir(parents=True, exist_ok=True)
    outputs_figures.mkdir(parents=True, exist_ok=True)

    alias_map = load_hgnc_alias_map(repo_root / "single_cell_mechinterp/external/hgnc_complete_set.txt")

    expanded_edges_path = outputs_tables / "expanded_calibration_edges_aggregated.csv"
    if not expanded_edges_path.exists():
        raise FileNotFoundError(
            f"Missing expanded edges: {expanded_edges_path}. Run run_followup_identifiability_extensions.py first."
        )
    expanded_edges = pd.read_csv(expanded_edges_path)

    # 1) Expanded overlap-rich perturbation cohorts.
    targeted_summary, targeted_edges, targeted_backgrounds = load_targeted_cohorts(
        repo_root=repo_root,
        alias_map=alias_map,
        permutations=int(args.permutations),
        seed=int(args.seed) + 31,
    )
    targeted_summary.to_csv(outputs_tables / "targeted_perturbation_cohort_summary.csv", index=False)
    targeted_edges.to_csv(outputs_tables / "targeted_perturbation_edge_labels.csv", index=False)
    plot_targeted_cohort_precision_lift(
        summary=targeted_summary,
        output_path=outputs_figures / "targeted_perturbation_precision_lift.png",
    )

    # 2) Larger-set pathway and cell-state enrichment.
    targeted_go = compute_targeted_go_enrichment(
        repo_root=repo_root,
        targeted_edges=targeted_edges,
        background_by_cohort=targeted_backgrounds,
    )
    targeted_go.to_csv(outputs_tables / "targeted_perturbation_target_go_enrichment.csv", index=False)
    targeted_go_source_matched = compute_source_matched_go_null(
        repo_root=repo_root,
        targeted_edges=targeted_edges,
        background_by_cohort=targeted_backgrounds,
        permutations=int(args.permutations),
        seed=int(args.seed) + 17,
        top_terms_per_scope=int(args.go_source_matched_terms),
    )
    targeted_go_source_matched.to_csv(
        outputs_tables / "targeted_perturbation_target_go_source_matched_null.csv",
        index=False,
    )

    genes_of_interest = set(targeted_edges["target_norm"].astype(str)) if not targeted_edges.empty else set()
    marker_stats, marker_set = compute_tcell_marker_stats(
        repo_root=repo_root,
        genes_of_interest=genes_of_interest,
        alias_map=alias_map,
        top_n_markers=int(args.top_n_tcell_markers),
    )
    marker_stats.to_csv(outputs_tables / "immune_tcell_marker_stats.csv", index=False)
    cell_state = cell_state_enrichment(
        targeted_edges=targeted_edges,
        marker_genes=marker_set,
        permutations=int(args.permutations),
        seed=int(args.seed),
    )
    cell_state.to_csv(outputs_tables / "targeted_perturbation_cell_state_enrichment.csv", index=False)
    plot_cell_state_enrichment(
        cell_state=cell_state,
        output_path=outputs_figures / "targeted_perturbation_cell_state_enrichment.png",
    )

    # 3) Empirical non-MAR proxy modeling from curation metadata.
    non_mar_features, non_mar_summary, non_mar_coefficients, non_mar_deciles = fit_empirical_missingness_models(
        repo_root=repo_root,
        edges=expanded_edges,
        alias_map=alias_map,
    )
    non_mar_features.to_csv(outputs_tables / "empirical_non_mar_edge_features.csv", index=False)
    non_mar_summary.to_csv(outputs_tables / "empirical_non_mar_model_summary.csv", index=False)
    non_mar_coefficients.to_csv(outputs_tables / "empirical_non_mar_model_coefficients.csv", index=False)
    non_mar_deciles.to_csv(outputs_tables / "empirical_non_mar_score_deciles.csv", index=False)
    ipw_top_k_values = parse_top_k_values(args.ipw_top_k)
    ipw_profiles = compute_ipw_precision_profiles(
        feature_frame=non_mar_features,
        top_k_values=ipw_top_k_values,
        min_propensity=float(args.ipw_min_propensity),
    )
    ipw_profiles.to_csv(outputs_tables / "empirical_non_mar_ipw_precision_profiles.csv", index=False)
    plot_ipw_precision_shift(
        ipw_profiles=ipw_profiles,
        output_path=outputs_figures / "empirical_non_mar_ipw_precision_shift.png",
        focus_top_k=int(args.ipw_focus_top_k),
    )

    print("Next-step blocker analyses complete.")
    print(f"Tables: {outputs_tables}")
    print(f"Figures: {outputs_figures}")


if __name__ == "__main__":
    main()
