# Data and model access

The fast reproduction path uses only released derived tables. A full rerun requires the following public third-party assets, which are intentionally not committed because of size and upstream licensing.

## Expression environments

| Environment | Primary source | Expected file under `reproduction_workspace/single_cell_mechinterp/data/raw/` |
|:--|:--|:--|
| Tabula Sapiens kidney | Tabula Sapiens Consortium, *Science* (2022), DOI `10.1126/science.abl4896` | `tabula_sapiens_kidney.h5ad` |
| Tabula Sapiens lung | Tabula Sapiens Consortium, *Science* (2022), DOI `10.1126/science.abl4896` | `tabula_sapiens_lung.h5ad` |
| Tabula Sapiens immune subset | Same atlas; deterministic 20,000-cell study subset | `tabula_sapiens_immune_subset_20000.h5ad` |
| External lung | Travaglini et al., *Nature* (2020), DOI `10.1038/s41586-020-2922-4` | `krasnow_lung_smartsq2.h5ad` |

The paper reports the exact preprocessing filters and cell caps. Atlas releases can change metadata schemas; retain the source release identifier in any independent rerun.

## Perturbation cohorts

| Cohort | Public accession | Expected processed file under `reproduction_workspace/single_cell_mechinterp/data/perturb/` |
|:--|:--|:--|
| Adamson et al. Perturb-seq | GEO `GSE90546`; BioProject `PRJNA354963` | `adamson/perturb_processed_symbols.h5ad` |
| Dixit et al. K562, 13 days | GEO `GSE90063` | `dixit/perturb_processed_symbols.h5ad` |
| Dixit et al. K562, 7 days | GEO `GSE90063` | `dixit_7_days/perturb_processed_symbols.h5ad` |
| Shifrut et al. primary T cells | GEO `GSE119450` | `shifrut/perturb_processed_symbols.h5ad` |

The exact observed cell and gene counts are recorded in `data/derived/dataset_inventory.csv`. Processed matrices use gene symbols and preserve perturbation/control labels from the source studies.

## Model and annotations

Place the official scGPT repository and whole-human checkpoint at:

```text
reproduction_workspace/single_cell_mechinterp/external/scGPT/
reproduction_workspace/single_cell_mechinterp/external/scGPT_checkpoints/whole-human/best_model.pt
reproduction_workspace/single_cell_mechinterp/external/scGPT_checkpoints/whole-human/vocab.json
```

The configurations also expect:

```text
reproduction_workspace/single_cell_mechinterp/external/gene_info.csv
reproduction_workspace/single_cell_mechinterp/external/hgnc_complete_set.txt
reproduction_workspace/single_cell_mechinterp/external/networks/dorothea_human.tsv
reproduction_workspace/single_cell_mechinterp/external/networks/trrust_human.tsv
```

Use the official scGPT, HGNC, DoRothEA/OmniPath, and TRRUST distributions. Record download dates and checksums because annotation releases are mutable. The released derived tables are the frozen objects supporting the paper's numerical claims.

## Data governance

No controlled participant-level metadata are redistributed. The study uses public expression matrices and reports aggregate edge-level results. Users remain responsible for the terms of each upstream dataset and model.
