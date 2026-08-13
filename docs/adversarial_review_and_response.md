# Adversarial Review and Author Response

Review date: 13 August 2026

## A. Reviewer-Mode Critique of the Pre-Revision Draft

### Summary

The manuscript proposes identifiability diagnostics for evaluating regulatory-edge scores derived from single-cell foundation-model internals. It combines score/reference separation, sample-size scenarios, incomplete-reference stress tests, cross-reference concordance, and perturbation-derived checks. The question is important because apparently low edge-recovery performance can reflect both weak model signal and defective evaluation geometry. However, the submitted draft conflates cell-level effect detection with edge-level reference separation, uses reference-enriched candidate sets as if they supported discovery estimates, and relies on null models that do not preserve transcription-factor source structure. Those issues invalidate the strongest quantitative and biological claims in the draft.

### Strengths

- The paper asks a consequential evaluation question rather than presenting another uncalibrated edge-ranking result.
- It compares attention, model-intervention, and cross-context invariance scores under one audit framework.
- It has access to several public perturbation cohorts and two established regulatory references.
- The negative-result direction is scientifically useful if the estimands and nulls are repaired.
- Most inputs and intermediate outputs are already structured enough to support a reproducible correction pass.

### Weaknesses, Prioritized by Severity

1. **Fatal unit mismatch in the sample-size claim.** Cohen's d across labeled and unlabeled edges is inserted into a one-sample cell-level z-test equation and the result is called “required cells.” Edge observations and cells are different sampling units, so the headline cell requirements are not identified by that calculation.
2. **Reference-enriched candidate selection is presented as discovery evaluation.** The 225-edge panel was assembled from regulatory references across seeded runs. AUPR and score separation on this panel cannot be generalized to an unbiased genome-wide candidate universe.
3. **Unlisted edges are treated as biological negatives.** DoRothEA and TRRUST are incomplete, context-aggregated resources. A reference absence is an unlabeled state, not evidence that regulation is absent.
4. **Permutation nulls fail to preserve source structure.** Global label shuffling allows transcription-factor-specific prevalence and hubness to generate apparently significant transfer and perturbation results.
5. **Multiplicity is inconsistently controlled.** Several perturbation, top-k, and cell-state claims rely on raw permutation p-values across families of related tests.
6. **Edge bootstrap intervals ignore source clustering.** Edges sharing a transcription-factor source are dependent, making the original row bootstrap too narrow and its uncertainty interpretation optimistic.
7. **The empirical “non-MAR” and IPW claims are not identified.** Predictable reference membership establishes structured curation, not MNAR without latent truth. The reported propensity-weighted label rate is not a valid estimator of complete-truth precision.
8. **Perturbation validation has sparse overlap and source confounding.** The independent panel has only 9 Adamson and 30 edges in each Dixit subset; Shifrut has no overlap. This is insufficient for a positive biological validation claim.
9. **The targeted perturbation panels are not prospective validation sets.** Their candidate lists were constructed using perturbation-responsive targets, producing prevalences of 0.54--0.88. They are useful design audits but cannot establish independent predictive validity.
10. **Stability evidence is underpowered and asymmetric.** Only 7 strict and 22 relaxed edges repeat across runs. Attention values are almost unchanged because the attention extraction is not varied by the causal-run seed, so its apparent stability is not comparable to causal/invariance stability.
11. **Biological interpretation exceeds corrected evidence.** No pathway or cell-state result survives a source-matched multiplicity correction. The draft nevertheless describes selective biological corroboration.
12. **The code-availability statement is false.** The cited GitHub repository does not exist, which is a submission-blocking reproducibility problem.
13. **Several bibliography records are inaccurate or incomplete.** Examples include incorrect author metadata for scGPT and BEELINE and an insufficiently verified venue for the causal-mediation citation.

### Questions for the Authors

1. What is the exact sampling unit in the sample-complexity equation: cells, edges, donors, or independent model interventions?
2. How were all candidate source-target pairs selected before any reference or perturbation labels were used?
3. Which preprocessing, model checkpoint, intervention, cell-sampling, and score-aggregation settings generated each of the ten edge tables?
4. Why should an edge absent from DoRothEA/TRRUST be considered a negative rather than unlabeled?
5. Do uncertainty intervals remain nonzero when transcription-factor sources, rather than rows, are resampled?
6. Do permutation results survive nulls that preserve each source's positive count?
7. Which family of hypotheses defines each BH correction, and were those families specified before inspecting p-values?
8. How much of cross-reference AUPR is explained by source degree or target composition?
9. What intervention on model internals produced the causal score, and why does that intervention constitute evidence about the model rather than biological causality?
10. Are attention scores compared with a seed-varying negative control, or are identical attention matrices reused across causal seeds?
11. Do perturbation-derived labels come from data independent of candidate-target selection?
12. Which pathway or cell-state result remains after source-matched null calibration and multiplicity control?
13. What biological hypothesis is supported if all corrected perturbation and pathway tests are null?
14. Where can reviewers obtain the exact code and derived tables from a public, versioned archive?

### Likely Score Band

**Weak reject.** The evaluation problem is valuable, but the pre-revision draft's central numerical claim uses the wrong unit, the strongest validations use invalid nulls or circular candidate sets, and the public reproducibility statement is not true.

### Reject Rationale in One Sentence

The manuscript cannot support cell-level identifiability or biological edge-recovery claims because its calibration, candidate selection, and null models operate on incompatible or confounded units.

## B. Prioritized Improvement Backlog

| Priority | Item | Why it matters | Concrete action | Evidence needed | Effort | Stop condition | Status |
|---:|---|---|---|---|---|---|---|
| 1 | Repair the sampling unit | The headline bound is otherwise invalid | Derive a paired within-cell intervention-effect equation and estimate its standardized effect from `effect_mean/effect_std`, with small-sample correction | New effect and cell-requirement tables; formula test | Medium | Every numerical cell claim uses a cell-level effect and explicitly excludes biological identification | Completed |
| 2 | Expose candidate selection | Reference enrichment otherwise creates circular performance claims | Document pair construction and restrict the 225-edge panel to conditional diagnostics | Methods and limitation rewrite | Small | No population-level discovery claim is based on this panel | Completed |
| 3 | Replace “negative” with “unlisted” | Reference absence is not biological absence | Rewrite estimands and labels throughout | Terminology sweep | Small | All reference comparisons use listed/unlisted language | Completed |
| 4 | Make nulls source-aware | Source composition can create false positives | Permute labels within source; source-match top-k nulls | Corrected cross-reference and perturbation tables | Medium | Per-source label counts are invariant under every relevant null | Completed |
| 5 | Control multiplicity | Raw p-values otherwise overstate evidence | Apply BH separately to prespecified AUPR, AUROC, top-k, cell-state, and pathway families | q-value columns and tests | Small | No inferential claim relies only on raw p | Completed |
| 6 | Cluster uncertainty by source | Edge-level bootstrap is anti-conservative | Resample source clusters for Cohen's d intervals | Source-cluster confidence intervals | Medium | Main calibration intervals preserve source dependence | Completed |
| 7 | Remove invalid IPW precision | The estimator has no identified complete-truth target | Exclude the IPW result and call the empirical result structured curation, not MNAR | Curation-model ablation with grouped out-of-fold evaluation | Medium | No corrected-precision or empirical-MNAR claim remains | Completed |
| 8 | Regrade perturbation evidence | Sparse/circular panels cannot support biology | Separate independent sparse-overlap checks from targeted design audits; use source-aware nulls | Corrected 9-test and 4-cohort summaries | Medium | Null results are reported as null; circular panels are not called prospective | Completed |
| 9 | Regrade biological interpretation | Null enrichment cannot support pathways | Report pathway/cell-state analyses as falsification tests | Source-matched pathway and BH cell-state results | Small | No named pathway or cell state is claimed as discovered | Completed |
| 10 | Audit every citation | Incorrect citations undermine trust | Verify every retained entry against a primary record and remove unused records | Reference verification ledger | Medium | Every bibliography entry has a checked primary URL | Completed |
| 11 | Repair code availability | A nonexistent repository blocks submission | Create a public, versioned repository with derived inputs, code, tests, figures, and build instructions | Resolving GitHub URL and release manifest | Medium | Fresh clone reproduces final figures/tables without private paths | Completed |
| 12 | Rebuild paper and figures | Old prose and plots encode invalid claims | Rewrite around estimand separation and regenerate figures | Final Markdown/PDF and visual QA | Large | All claims map to corrected artifacts and PDF pages pass visual inspection | Completed |

## C. Author Response to the Top Five Objections

### 1. Unit mismatch

**Response:** Accepted. All old numerical “required cells” results based on cross-edge Cohen's d were removed. The revised analysis computes a within-cell paired standardized model-intervention effect, applies an exact small-sample correction, and uses that quantity in the cell-level design equation. The paper states that this detects a model-output response and does not identify biological regulation.

### 2. Circular/reference-enriched candidate panel

**Response:** Accepted. The revised paper describes the 225-edge set as a reference-enriched case-study panel. Its analyses are conditional diagnostics only. No genome-wide AUPR or discovery-performance claim is made.

### 3. Invalid source structure in nulls

**Response:** Accepted. Cross-reference and perturbation labels are now permuted within transcription-factor source, and top-k nulls sample within source without excluding observed top edges. The formerly promising Dixit 7-day attention result changes from raw global `p=0.009` to within-source `p=0.129`; no perturbation AUPR test survives BH (`q>=0.51`).

### 4. Curation/IPW overclaim

**Response:** Accepted. The paper no longer claims empirical MNAR or corrected precision. Repeated five-fold grouped models show that topology and other-reference metadata predict reference membership, whereas score-only models perform at or below prevalence. This supports structured curation only.

### 5. Unsupported biological interpretation

**Response:** Accepted. No pathway, cell-state, or perturbation result is described as a discovery. The revised biological interpretation is a falsifiable negative conclusion: model-internal effects can be detectable while failing to identify perturbation-responsive regulatory targets under source-aware evaluation.

## D. Changelog Mapped to the Backlog

- Added cell-level intervention effect extraction across 20 seed-by-environment files, Hedges small-sample correction, and paired-cell requirement scenarios.
- Added source-cluster bootstrap intervals for reference-listed versus unlisted score separation.
- Replaced global cross-reference and perturbation permutations with within-source permutations.
- Corrected the source-matched top-k null so observed top edges remain eligible and sampling is without replacement.
- Added BH q-values to all prespecified inferential families.
- Added repeated grouped curation-model ablations separating score, topology, and other-reference features.
- Removed IPW precision and empirical-MNAR claims from the paper.
- Reclassified targeted perturbation panels as circular design audits.
- Regenerated three publication figures around estimand separation, source-aware validation, and curation structure.
- Rebuilt and manually verified the complete bibliography, including six directly relevant papers from the author's Scholar profile.
- Rewrote the manuscript title, abstract, methods, results, biological interpretation, limitations, conclusion, and availability sections.

## E. Post-Fix Claim Stress Test

| Main claim | Evidence | Vulnerability | Patch applied |
|---|---|---|---|
| Cell-level model-intervention effects are often detectable | Figure 1B; paired-cell requirement table | Medium | Uses only within-cell standardized effects, small-sample correction, and an explicit model-effect estimand |
| Edge scores weakly separate union-listed from unlisted edges | Figure 1A; source-cluster intervals | Low | Source-cluster intervals all cross zero; claim is explicitly negative |
| Reference membership is structured by topology and reference overlap | Figure 3A; repeated grouped OOF ablations | Medium | “Structured curation” replaces unidentifiable MNAR language |
| Conditional cross-reference concordance is asymmetric | Figure 2A-B; two of six BH-significant tests | Medium | Source-stratified nulls and hub baseline; no held-out or discovery wording |
| Perturbation checks do not support regulatory-target recovery | Figure 2C; zero of nine BH-significant tests | Low | Source-stratified nulls, multiplicity control, sparse-overlap disclosure |
| No pathway or T-cell-state mechanism is established | Supplementary tables; zero corrected findings | Low | Named biological claims removed; null is the reported result |
| Detectability of a model response does not imply biological edge truth | Joint pattern across Figures 1-3 | Low | Estimands separated throughout and causal language restricted to model interventions |

## F. Interpretability Validity Stress Test

| Failure mode | Pre-revision state | Final treatment |
|---|---|---|
| Cherry-picking | Selective perturbation p-values emphasized | Complete test families and BH q-values reported |
| Circular reasoning | Reference-enriched and perturbation-targeted panels called validation | Panels are disclosed as conditional or circular; no prospective claim remains |
| Correlation presented as mechanism | Score/reference agreement described biologically | Listed/unlisted concordance is kept separate from biological causality |
| Missing negative controls | Global permutation and hub checks were incomplete | Within-source permutations, source-matched top-k nulls, prevalence, and hub baselines added |
| Lack of causal grounding | Model ablation effects conflated with biological effects | “Model intervention” is used consistently; biological causality is explicitly not identified |
| Instability | Sparse repeat coverage understated | Exact repeated-edge counts and non-comparable attention seed variation disclosed |

## G. Remaining Cannot-Fix-Here Items

No unresolved item is allowed to support a positive claim in the final paper. A genuinely prospective biological validation would require candidate pairs specified without using perturbation responses, adequate source overlap, donor-aware replication, and an independent held-out cohort. That experiment would strengthen a future biological-discovery paper, but it is not required for the final manuscript's narrower methodological claim that common evaluation designs can confound model-effect detectability with biological edge identification.

## H. Final Post-Revision Verdict

**READY for submission to a methods-focused computational biology, evaluation, or mechanistic-interpretability venue after venue-template formatting.** The fatal sampling-unit error, source-confounded nulls, multiplicity gaps, circular validation language, unsupported IPW/MNAR claims, inaccurate references, absent public repository, and presentation defects have all been corrected. The remaining limitations are properties of the deliberately narrow evidence base and are disclosed rather than used to support positive biological claims.

The likely post-revision score band is **borderline to weak accept** at a well-matched methods venue. The work remains unsuitable for a discovery-centric or top-tier broad-claim venue because the reference-enriched candidate universe and sparse perturbation overlap cannot establish genome-wide biological edge recovery.
