# Paper Quality Deliverables

Final gate date: 13 August 2026

## A. Verdict

**READY for submission to a methods-focused computational biology, evaluation, or mechanistic-interpretability venue after venue-template formatting.**

The central claim is that cell-level detectability of a foundation-model intervention, concordance with incomplete curated references, and biological regulatory-edge identification are distinct estimands; the first does not establish the third.

Main contributions:

- A three-estimand audit separating model effects, reference concordance, and perturbation concordance.
- A corrected paired within-cell design equation and effect calibration from 20 seed-by-environment files.
- Source-cluster uncertainty, within-source nulls, hub baselines, grouped out-of-fold curation ablations, and prespecified BH families.
- A complete negative-result audit showing weak reference separation and no corrected perturbation, top-k, cell-state, or pathway support.
- A public reproducibility package with frozen derived evidence, tests, exact configurations, and final figures.

## B. Top Reviewer Objections and Resolution

1. The original cell calculation mixed edge and cell units. It was replaced with paired within-cell standardized effects and tested cell units.
2. The 225-edge panel is reference-enriched. It is now explicitly conditional and supports no genome-wide discovery estimate.
3. Global nulls ignored transcription-factor structure. All relevant label permutations and top-k/pathway nulls now preserve source composition.
4. Reference absence and curation propensity were overinterpreted. The paper uses listed/unlisted language and makes no empirical-MNAR or corrected-precision claim.
5. Biological interpretation exceeded perturbation evidence. All null families are reported, targeted panels are labeled circular, and no pathway or cell state is claimed as discovered.

## C. Revised Paper

- Final source: `reports/identifiability_bounds_submission_paper.md`
- Final PDF: `reports/identifiability_bounds_submission_paper.pdf`
- Adversarial review and response: `reports/adversarial_review_and_response.md`

## D. Figure and Table Audit

The complete audit is in `reports/figure_table_audit.md`. All three final figures and all 14 PDF pages passed visual QA.

## E. Claims Audit

The post-fix claim map is in `reports/claims_table.csv`. No high-vulnerability claim remains; medium vulnerability is confined to explicitly conditional cell-design, curation, and cross-reference results.

## F. References

- BibTeX database: `reports/identifiability_bounds_references.bib`
- Manual verification ledger: `reports/reference_verification_audit.md`
- Final count: 27 cited keys and 27 bibliography entries, each checked against a primary DOI, publisher, PubMed, proceedings, or arXiv record.
- Six directly relevant papers from the author's Google Scholar profile were verified and integrated where they support the argument.

## Submission Scope

The paper is good enough for submission as a focused methods paper. It is not strong enough for a discovery-centric or top-tier broad-claim venue because the candidate universe is reference-enriched and perturbation overlap is sparse. A future positive biological paper would require prospectively specified candidates, overlap-rich independent perturbations, donor-aware replication, and a held-out cohort.
