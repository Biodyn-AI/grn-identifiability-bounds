# GRN Identifiability Bounds

Reproducibility package for **Separating Model-Effect Detectability from Regulatory-Edge Identification in Single-Cell Foundation Models**.

The paper audits a common interpretability error: a detectable response to an intervention inside a model is not, by itself, identification of a biological regulatory edge. The case study uses scGPT across kidney, lung, immune, and external-lung expression environments and validates candidate rankings against incomplete curated references and public perturbation screens.

## Scope of the claim

This is a methods-focused audit, not a biological-discovery resource. Its candidate universe is deliberately reference-enriched and cannot estimate genome-wide discovery performance. The released evidence supports the following conclusions:

- The audit contains 225 unique source-target candidates from 65 source clusters; 133 are listed in DoRothEA, TRRUST, or both.
- Across 1,032 edge-environment estimates, the median bias-corrected within-cell model-intervention effect is 1.80.
- All three union-reference Cohen's d source-cluster intervals cross zero.
- Two of six conditional cross-reference AUPR tests survive BH correction, but source hubness is stronger than every model score in that transfer direction.
- None of 9 perturbation AUPR, 12 source-matched top-k, 5 cell-state, or 250 source-matched pathway tests survive their prespecified BH corrections.

The final paper is in [`paper/identifiability_bounds_submission_paper.pdf`](paper/identifiability_bounds_submission_paper.pdf). The adversarial review and author response are in [`docs/adversarial_review_and_response.md`](docs/adversarial_review_and_response.md).

## Fast reproduction

Python 3.11 was used for the final release. The following path is self-contained and does not require model weights or large single-cell matrices.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python analysis/verify_results.py
python analysis/generate_figures.py \
  --figures-only \
  --tables-dir data/derived \
  --figures-dir reproduced/figures
pytest -q
```

Expected verification summary:

```text
unique_edges: 225
source_clusters: 65
cross_reference_significant: 2
perturbation_significant: 0
top_k_significant: 0
cell_state_significant: 0
pathway_significant: 0
cell_effect_estimates: 1032
```

The figure command recreates the three publication figures under `reproduced/figures/`. `MANIFEST.sha256` records checksums for the released source tables and artifacts.

## Repository contents

| Path | Purpose |
|:--|:--|
| `analysis/` | Figure regeneration, headline verification, and compact statistical implementations |
| `data/derived/` | Versioned edge-level and summary tables used in the paper |
| `figures/` | Final publication figures |
| `paper/` | Final Markdown source, BibTeX database, PDF, and figure assets |
| `docs/` | Reference audit, adversarial review, claim audit, and reproduction notes |
| `reproduction_workspace/` | Original-path-contract scripts, source modules, and exact base/multiseed configs for a full rerun |
| `tests/` | Regression tests for sampling units, grouped nulls, multiplicity, deduplication, and headline values |

## Full model rerun

The complete rerun is substantially more expensive and requires the public expression matrices, reference files, scGPT source code, and the pretrained whole-human checkpoint. Those third-party assets are not redistributed. Exact accessions, expected filenames, and execution stages are documented in [`docs/data_access.md`](docs/data_access.md) and [`docs/full_reproduction.md`](docs/full_reproduction.md).

The `reproduction_workspace/` preserves the directory contract used by the released scripts. It includes all project analysis scripts, scGPT wrapper/evaluation modules, causal-intervention code, candidate-pair files, and the 20 seed-by-environment configurations used for the cell-level audit. Derived tables are released separately so that every paper claim can be inspected without repeating GPU/model inference.

## Statistical safeguards

- Source-cluster bootstrap intervals for edge/reference effect sizes
- Within-source permutation nulls for rank metrics
- Stratified grouped out-of-fold models for curation-structure ablations
- Strict-before-relaxed deduplication within seed and edge
- Paired within-cell effect sizes with a one-sample Hedges correction
- Source-matched top-k and pathway nulls
- Prespecified BH correction families

The compact implementations in `analysis/statistical_core.py` are tested independently from the larger analysis scripts.

## Build the paper

With Pandoc and XeLaTeX installed:

```bash
cd paper
pandoc identifiability_bounds_submission_paper.md \
  --citeproc \
  --pdf-engine=xelatex \
  -o identifiability_bounds_submission_paper.pdf
```

## License and citation

Code is released under the MIT License. Dataset, model, reference-network, and publication assets remain subject to their original terms. Citation metadata are provided in [`CITATION.cff`](CITATION.cff).
