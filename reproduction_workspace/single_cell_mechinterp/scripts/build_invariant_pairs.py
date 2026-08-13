from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import pandas as pd
import scanpy as sc

from src.eval.dorothea import load_dorothea
from src.eval.gene_symbols import load_hgnc_alias_map, normalize_edges, normalize_gene_names


def _parse_named_paths(values: Iterable[str], label: str) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{label} entries must use name=path format: '{value}'")
        name, path_str = value.split("=", 1)
        name = name.strip()
        path = Path(path_str.strip())
        if not name:
            raise ValueError(f"{label} entry has an empty name: '{value}'")
        if name in mapping:
            raise ValueError(f"Duplicate {label} name: '{name}'")
        mapping[name] = path
    return mapping


def _common_gene_set(
    processed_paths: Dict[str, Path],
    alias_map: Dict[str, str],
) -> Tuple[set[str], pd.DataFrame]:
    common: set[str] | None = None
    stats_rows = []
    for env, path in processed_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Processed h5ad not found for '{env}': {path}")
        adata = sc.read_h5ad(path, backed="r")
        normalized = normalize_gene_names(adata.var_names.values, alias_map)
        env_genes = {gene for gene in normalized if gene}
        if adata.file is not None:
            adata.file.close()
        stats_rows.append({"environment": env, "n_genes": len(env_genes)})
        if common is None:
            common = env_genes
        else:
            common &= env_genes

    if common is None:
        return set(), pd.DataFrame(stats_rows)
    return common, pd.DataFrame(stats_rows)


def _load_reference_union(
    reference_paths: Dict[str, Path],
    alias_map: Dict[str, str],
    confidence_levels: list[str] | None,
) -> pd.DataFrame:
    frames = []
    for name, path in reference_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Reference file not found for '{name}': {path}")
        edges = load_dorothea(str(path), confidence_levels=confidence_levels)
        edges = normalize_edges(edges, alias_map)[["source", "target"]].drop_duplicates()
        edges["reference"] = name
        frames.append(edges)
    if not frames:
        raise ValueError("At least one reference file is required")
    return pd.concat(frames, ignore_index=True)


def _load_source_allowlist(
    allowlist_path: Path | None,
    alias_map: Dict[str, str],
) -> set[str] | None:
    if allowlist_path is None:
        return None
    if not allowlist_path.exists():
        raise FileNotFoundError(f"Source allowlist not found: {allowlist_path}")
    symbols: set[str] = set()
    for line in allowlist_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#"):
            continue
        norm = normalize_gene_names([raw], alias_map)[0]
        if norm:
            symbols.add(norm)
    if not symbols:
        raise ValueError(f"No valid source symbols parsed from allowlist: {allowlist_path}")
    return symbols


def build_pairs(
    processed_paths: Dict[str, Path],
    reference_paths: Dict[str, Path],
    output_path: Path,
    summary_path: Path,
    metadata_path: Path,
    alias_path: Path | None,
    confidence_levels: list[str] | None,
    source_allowlist_path: Path | None,
    max_pairs: int,
    seed: int,
) -> None:
    alias_map = load_hgnc_alias_map(str(alias_path) if alias_path else None)
    common_genes, coverage_df = _common_gene_set(processed_paths, alias_map)
    source_allowlist = _load_source_allowlist(source_allowlist_path, alias_map)

    reference_union = _load_reference_union(reference_paths, alias_map, confidence_levels)
    reference_union = reference_union[
        reference_union["source"].isin(common_genes)
        & reference_union["target"].isin(common_genes)
    ].copy()
    if reference_union.empty:
        raise ValueError("No reference edges remain after filtering to common genes")

    by_edge = (
        reference_union.groupby(["source", "target"], as_index=False)["reference"]
        .agg(lambda refs: ",".join(sorted(set(refs))))
        .rename(columns={"reference": "references"})
    )
    by_edge["n_references"] = by_edge["references"].str.count(",") + 1
    if source_allowlist is not None:
        by_edge = by_edge[by_edge["source"].isin(source_allowlist)].reset_index(drop=True)
        if by_edge.empty:
            raise ValueError(
                "No reference edges remain after applying source allowlist to common-gene filtered edges"
            )

    if max_pairs > 0 and len(by_edge) > max_pairs:
        sampled = by_edge.sample(n=max_pairs, random_state=seed)
    else:
        sampled = by_edge
    sampled = sampled.sort_values(["source", "target"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sampled[["source", "target"]].to_csv(output_path, sep="\t", index=False)

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(summary_path, sep="\t", index=False)

    reference_counts = (
        reference_union["reference"].value_counts().rename_axis("reference").reset_index(name="n_edges")
    )
    metadata = {
        "n_common_genes": int(len(common_genes)),
        "n_reference_edges_filtered": int(len(by_edge)),
        "n_pairs_selected": int(len(sampled)),
        "seed": int(seed),
        "max_pairs": int(max_pairs),
        "confidence_levels": confidence_levels or [],
        "source_allowlist_path": str(source_allowlist_path) if source_allowlist_path else None,
        "n_source_allowlist_symbols": int(len(source_allowlist)) if source_allowlist else 0,
        "processed_paths": {env: str(path) for env, path in processed_paths.items()},
        "reference_paths": {name: str(path) for name, path in reference_paths.items()},
        "reference_edge_counts_filtered": {
            row["reference"]: int(row["n_edges"]) for _, row in reference_counts.iterrows()
        },
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    coverage_table_path = summary_path.with_name(summary_path.stem + "_gene_coverage.tsv")
    coverage_df.sort_values("environment").to_csv(coverage_table_path, sep="\t", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a shared TF-target pair list for invariant causal edge analysis."
    )
    parser.add_argument(
        "--processed",
        action="append",
        required=True,
        help="Processed expression matrix per environment (name=path). Repeat for each environment.",
    )
    parser.add_argument(
        "--reference",
        action="append",
        required=True,
        help="Reference edge file (name=path). Repeat for each reference.",
    )
    parser.add_argument(
        "--output",
        default="configs/invariant_causal_pairs.tsv",
        help="Output TSV with source,target columns.",
    )
    parser.add_argument(
        "--summary",
        default="outputs/invariant_causal_edges/pairs/invariant_causal_pairs_with_refs.tsv",
        help="Output TSV including reference membership metadata.",
    )
    parser.add_argument(
        "--metadata",
        default="outputs/invariant_causal_edges/pairs/invariant_causal_pairs_metadata.json",
        help="Output metadata JSON.",
    )
    parser.add_argument(
        "--hgnc-alias",
        default="external/hgnc_complete_set.txt",
        help="HGNC alias mapping TSV.",
    )
    parser.add_argument(
        "--confidence",
        action="append",
        default=None,
        help="Confidence levels for DoRothEA-like references. Repeat flag to set multiple values.",
    )
    parser.add_argument(
        "--source-allowlist",
        default=None,
        help="Optional newline-delimited file of source gene symbols to keep.",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=120,
        help="Maximum number of positive reference edges to keep before adding random controls.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_pairs(
        processed_paths=_parse_named_paths(args.processed, "processed"),
        reference_paths=_parse_named_paths(args.reference, "reference"),
        output_path=Path(args.output),
        summary_path=Path(args.summary),
        metadata_path=Path(args.metadata),
        alias_path=Path(args.hgnc_alias) if args.hgnc_alias else None,
        confidence_levels=list(args.confidence) if args.confidence else ["A", "B", "C", "D"],
        source_allowlist_path=Path(args.source_allowlist) if args.source_allowlist else None,
        max_pairs=int(args.max_pairs),
        seed=int(args.seed),
    )


if __name__ == "__main__":
    main()
