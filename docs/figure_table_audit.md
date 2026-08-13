# Final Figure and Table Audit

Audit date: 13 August 2026

## Main Figures

### Figure 1: Detectability is not edge identification

- Source: `outputs/figures/final_construct_separation.png`
- Evidence: panel A reports union-listed versus unlisted Cohen's d with source-cluster intervals; panel B shows bias-corrected paired within-cell effects by environment.
- Reviewer risks checked: no cross-edge effect is called a cell-level effect; log scale is labeled; environments and score-family colors are consistent; confidence intervals visibly cross zero.
- Final status: passed visual inspection at 320 dpi. Labels, markers, and error bars remain readable in the compiled PDF.

### Figure 2: Source structure and multiplicity change validation conclusions

- Source: `outputs/figures/final_reference_perturbation_audit.png`
- Evidence: panels A-B compare score AUPR with prevalence and source-hub baselines; panel C reports perturbation AUPR lift with the corrected family minimum q-value.
- Reviewer risks checked: source-aware q-values rather than raw p-values are annotated; hub and prevalence baselines use distinct line styles; no sparse perturbation result is described as validation success.
- Final status: passed visual inspection at 320 dpi. The previous annotation overlap was removed.

### Figure 3: Curation structure and paired-cell requirements

- Source: `outputs/figures/final_curation_cell_requirements.png`
- Evidence: panel A shows repeated grouped out-of-fold curation ablations; panel B shows idealized paired-cell requirements across effect quantiles and test-family sizes.
- Reviewer risks checked: no in-sample model performance is shown; prevalence lines are task-colored; both axes and independent-cell units are explicit; idealized assumptions are stated in the caption and text.
- Final status: passed visual inspection at 320 dpi.

## Main Tables

### Table 1: Study components and inferential roles

- Purpose: prevents candidate panels, expression environments, curated references, and perturbation cohorts from being treated as exchangeable evidence.
- Audit: counts match released inventories; no local path appears; the table remains on one PDF page.
- Final status: passed.

### Table 2: Union-reference separation

- Purpose: reports effect sizes and source-cluster intervals for all three score families.
- Audit: values match `expanded_effect_size_calibration.csv`; all intervals cross zero; listed/unlisted terminology is used.
- Final status: passed.

### Table 3: Corrected inferential families

- Purpose: reports complete family sizes and corrected outcomes for cross-reference, perturbation, top-k, cell-state, and pathway tests.
- Audit: family denominators are 6, 9, 12, 5, and 250; counts match `final_main_evidence_summary.csv` and source tables.
- Final status: passed.

## Supplementary Tables

- `expanded_calibration_edges_aggregated.csv`: 225 unique edges and 65 sources; strict/relaxed views deduplicated within seed before aggregation.
- `cell_level_intervention_effects_aggregated.csv`: 1,032 edge-environment estimates; paired effect unit and seed support are explicit.
- `cross_reference_permutation_validation.csv`: source-preserving nulls and BH q-values for complete AUPR/AUROC families.
- `curation_structure_model_ablation.csv`: repeated grouped out-of-fold summaries, with prevalence reported for each task.
- `perturbation_validation_metrics.csv`: all nine candidate-overlap tests retained, including null findings.
- `perturbation_validation_topk_enrichment.csv`: all twelve source-matched top-k tests retained.
- `targeted_perturbation_cell_state_enrichment.csv`: all five tests retained; pooled raw significance is not interpreted after BH.
- `targeted_perturbation_target_go_source_matched_null.csv`: 250 tested terms retained; no source-matched BH significance.
- `run_level_stability_summary.csv` and `run_level_stability_summary_relaxed.csv`: exact strict/relaxed repeated-edge counts disclosed; attention reuse is described as non-comparable.

## PDF Layout Audit

- Final PDF: 14 A4 pages, embedded fonts, no encryption.
- Every page was rasterized and visually inspected after the final bibliography correction.
- No clipped text, overlapping annotations, duplicate captions, broken tables, orphan headings, or unreadably small labels remain.
- Citation audit: 27 citation keys used and 27 bibliography entries present; no missing or uncited records.
