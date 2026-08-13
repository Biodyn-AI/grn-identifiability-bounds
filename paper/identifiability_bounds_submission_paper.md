---
title: "Separating Model-Effect Detectability from Regulatory-Edge Identification in Single-Cell Foundation Models"
author: |
  Ihor Kendiukhov  
  Department of Computer Science, University of Tübingen, Tübingen 72076, Germany  
  ihor.kendiukhov@student.uni-tuebingen.de
date: "13 August 2026"
bibliography: identifiability_bounds_references.bib
link-citations: true
colorlinks: true
papersize: a4
fontsize: 10pt
geometry: margin=0.82in
linestretch: 1.04
header-includes:
  - \usepackage{booktabs}
  - \usepackage{microtype}
  - \usepackage{caption}
  - \captionsetup{font=small,labelfont=bf}
---

# Abstract

Mechanistic analyses of single-cell foundation models often interpret attention or in-model intervention scores as candidate gene-regulatory edges. A model-output response, agreement with an incomplete reference, and biological regulation are nevertheless different estimands. We audited these distinctions using a pretrained whole-human scGPT checkpoint across kidney, lung, immune, and external lung environments. The study combined 225 reference-enriched source-target pairs, cell-level ablation effects from 20 seed-by-environment files, DoRothEA and TRRUST annotations, and three public Perturb-seq cohorts with candidate overlap. Statistical safeguards included transcription-factor-source cluster bootstrap intervals, within-source permutation nulls, grouped out-of-fold curation models, and prespecified Benjamini-Hochberg correction families. Model interventions produced sizeable within-cell output shifts: across 1,032 edge-environment estimates (419 unique edges), the median bias-corrected standardized effect was 1.80. Under an idealized paired design, the median effect required 7 independent cells per edge for 225 Bonferroni-corrected tests, whereas the fifth-percentile effect required 482. This detectability did not translate into edge identification. Union-reference separation was weak for attention (Cohen's $d=0.098$, source-cluster 95% interval $[-0.174,0.299]$), intervention ($d=0.153$, $[-0.072,0.353]$), and invariance ($d=0.155$, $[-0.112,0.399]$) scores. Two of six conditional cross-reference AUPR tests survived correction, but only in the direction where source hubness outperformed every model score. None of nine perturbation AUPR tests, twelve source-matched top-$k$ tests, five cell-state tests, or 250 source-matched pathway tests survived correction. Reference membership was predicted better by topology or overlap with the other reference than by model scores. These results establish an evaluation boundary, not a biological-discovery claim: detectable internal dependence is insufficient to identify regulation under incomplete, source-structured references. We provide an auditable protocol for keeping these claims separate.

**Keywords:** single-cell foundation models; mechanistic interpretability; gene regulatory networks; identifiability; perturbation validation; incomplete references; multiple testing

# 1. Introduction

Single-cell foundation models provide a common representation space for transcriptomes and increasingly serve as substrates for mechanistic interpretation. Models such as scGPT, scFoundation, and Geneformer can transfer across datasets and tasks, making it tempting to treat their internal interactions as compressed regulatory knowledge [@cui2024scgpt; @hao2024scfoundation; @theodoris2023transfer]. Yet predictive utility and biological identification are not equivalent. A transformer can depend on a source token when producing a target representation because of co-expression, pretraining frequency, masking behavior, or distributed computation, without encoding a direct transcriptional regulation event.

This distinction matters because three questions are often collapsed into one. First, does modifying a source gene input change a model output for a target gene? Second, do resulting edge scores rank pairs found in a curated reference? Third, would manipulating the source in cells change the target through a biologically regulatory mechanism? The first is a property of the fitted model under a defined intervention. The second is concordance with a selective and context-aggregated annotation process. Only the third approaches biological causal identification, and even perturbation-response data do not by themselves distinguish direct regulation from downstream response. Calling all three "causal edge recovery" hides differences in sampling unit, missingness, and experimental target.

Prior single-cell interpretability studies reinforce the need for this separation. Attention-derived edge scores can fail to add information beyond gene-level features for perturbation-target prediction [@kendiukhov2026attention]. Causal circuit tracing can reveal reproducible internal architectures while its interventions remain interventions on a model rather than on a cell [@kendiukhov2026causal]. Sparse autoencoders can recover interpretable cell programs even when regulatory logic is limited [@kendiukhov2026saeprograms; @kendiukhov2026saeatlas], and exhaustive circuit maps can be dominated by redundancy, hub structure, and layer dependence [@kendiukhov2026exhaustive]. More generally, rankings can change across evaluation protocol axes even when the underlying scores do not [@kendiukhov2026ranking]. These observations motivate an audit that treats evaluation design as part of the scientific claim.

We ask a deliberately narrow question: **when can a detectable model intervention be interpreted as evidence that a source-target pair is biologically regulatory?** We answer by stress-testing a real scGPT case study rather than by assuming curated non-edges are ground-truth negatives. The analysis makes four contributions. It first defines separate estimands for cell-level model-effect detectability, reference concordance, and perturbation concordance. It then replaces an invalid edge-to-cell sample-size conversion with a paired within-cell design equation. Third, it evaluates score/reference and perturbation claims with source-cluster uncertainty, source-preserving nulls, explicit hub baselines, and multiplicity control. Finally, it provides a reproducible reporting protocol that exposes candidate enrichment, circular validation panels, sparse overlap, and non-comparable stability runs.

The central result is negative but actionable. Model-output interventions can be large enough to detect with modest cell counts for many tested pairs, while the same scores provide no robust perturbation-backed regulatory-edge identification under the available source-aware tests. The implication is not that the model contains no biological structure. It is that internal dependence, reference membership, and biological regulation require distinct evidence.

# 2. Related Work

## 2.1 Single-cell foundation models and regulatory interpretation

scGPT uses a transformer architecture and generative pretraining across single-cell data [@cui2024scgpt]. scFoundation scales masked modeling to large transcriptomic corpora [@hao2024scfoundation], while Geneformer demonstrated transfer learning for network-biology tasks [@theodoris2023transfer]. These models motivate internal analyses at gene, feature, head, layer, and circuit levels. However, evidence that a representation organizes cell identity or gene programs does not establish that a token-token score is a direct regulatory edge. The distinction is especially important for models trained on observational expression, where co-regulation and common-cause structure are abundant.

## 2.2 Interpretability scores are hypotheses, not mechanisms

Attention weights are not generally sufficient explanations of model behavior [@jain2019attention; @serrano2019interpretable]. Saliency methods can also pass visual plausibility checks while failing parameter or label randomization tests [@adebayo2018sanity]. Intervention-based methods strengthen faithfulness by asking whether a controlled model modification changes an output. Causal mediation, causal abstraction, and path patching formalize related questions about internal computation [@vig2020mediation; @geiger2021causal; @goldowskydill2023path]. Their causal object is still the model under intervention. Moving from model causality to biological causality requires an external bridge: an intervention on cells, an appropriate outcome, and a design that addresses context, indirect effects, and confounding.

## 2.3 GRN benchmarks and incomplete references

Single-cell gene-regulatory network benchmarks show that conclusions depend on the candidate universe, reference, and metric [@pratapa2020beeline]. DoRothEA integrates evidence for transcription-factor activities [@garciaalonso2019dorothea], and TRRUST curates literature-supported transcriptional relationships [@han2018trrust]. Both are useful positive-label resources, but absence from either is not a verified biological negative. Their source and target composition is also uneven. This makes precision-recall analysis appropriate for imbalance [@saito2015precisionrecall], but it does not solve label incompleteness or selective curation. Multiple testing requires an explicitly defined family; we use Benjamini-Hochberg (BH) for prespecified families [@benjamini1995fdr] and treat stronger dependence-robust procedures as a sensitivity principle rather than assuming independent hypotheses [@benjamini2001dependency]. We do not use inverse-probability weighting to "correct" reference precision because the probability that a true edge is curated is unobserved; valid weighting requires defensible inclusion probabilities [@seaman2013ipw].

# 3. Methods

## 3.1 Study scope and estimands

The study distinguishes three targets.

**Model-effect detectability** concerns the within-cell change in a model output after setting a source gene value to zero. Its sampling unit is a cell, conditional on a model checkpoint, preprocessing pipeline, source-target pair, and environment.

**Reference concordance** concerns whether a score differs between reference-listed and reference-unlisted pairs or ranks one incomplete reference conditional on absence from another. Its sampling unit is an edge, with dependence induced by shared transcription-factor sources. "Unlisted" is used throughout; it does not mean biologically negative.

**Perturbation concordance** concerns whether a model score ranks pairs whose target expression changes strongly after perturbing the source in an external single-cell screen. This is closer to biological evidence but remains a broad response label: it can include direct regulation, downstream pathways, stress responses, and technical effects.

No analysis in this paper identifies a direct biological causal edge. The strongest allowed interpretation is concordance with a specified external label under a specified candidate design.

## 3.2 Datasets and model environments

We analyzed a pretrained whole-human scGPT checkpoint [@cui2024scgpt] in four expression environments: Tabula Sapiens kidney, Tabula Sapiens lung, a 20,000-cell subset of Tabula Sapiens immune cells, and a Smart-seq2 human lung atlas. Tabula Sapiens provides a multi-organ human cell atlas [@tabulasapiens2022atlas]; the external lung data derive from the molecular human lung atlas of Travaglini and colleagues [@travaglini2020lung]. The environments were selected before the present audit and were not chosen according to validation performance.

Cells with fewer than 200 detected genes were removed, and genes observed in fewer than 3 cells were excluded. Counts were normalized to a total of 10,000 per cell and log-transformed. We selected 3,000 highly variable genes while retaining reference genes required by the candidate panel. Environment caps were 8,000 kidney cells, 15,000 lung cells, 15,000 immune cells, and 9,000 external lung cells. scGPT inputs contained at most 900 nonzero genes ordered by expression. Attention extraction used at most 180 randomly sampled cells per environment and averaged across layers and heads.

Public perturbation cohorts were Adamson et al. unfolded-protein-response Perturb-seq (68,603 cells, 4,888 genes; GEO GSE90546) [@adamson2016multiplexed], Dixit et al. K562 Perturb-seq at 13 days (19,268 cells, 21,713 genes) and 7 days (33,013 cells, 23,111 genes; GEO GSE90063) [@dixit2016perturbseq], and Shifrut et al. primary T-cell CROP-seq (52,236 cells, 33,694 genes; GEO GSE119450) [@shifrut2018screens]. These datasets differ in cell type, perturbation system, time point, and target coverage. They are therefore external stress tests, not exchangeable biological replicates.

\newpage

| Data component | Role in the audit | Key scope |
|:--|:--|:--|
| Tabula Sapiens kidney | scGPT environment | 11,376 available cells; cap 8,000 |
| Tabula Sapiens lung | scGPT environment | 65,847 available cells; cap 15,000 |
| Tabula Sapiens immune | scGPT environment and cell-state audit | 20,000-cell analysis subset |
| External Smart-seq2 lung | Cross-dataset scGPT environment | 9,409 available cells; cap 9,000 |
| Adamson Perturb-seq | External response labels | 86 usable perturbation sources |
| Dixit Perturb-seq, 13 and 7 days | External response labels | 10 usable sources at each time point |
| Shifrut CROP-seq | External response labels/design audit | 20 usable perturbation sources |

**Table 1. Data roles and analysis scope.** Cell caps refer to preprocessing before model analysis. Perturbation cohorts are not pooled because their biological systems and intervention designs differ.

## 3.3 Candidate construction and score definitions

The core panel is intentionally disclosed as a **reference-enriched case-study panel**. For each of five seeds (42, 43, 44, 46, and 146), up to 80 confidence-A/B DoRothEA/TRRUST pairs present in all four processed environments were sampled, and model-intervention runs also included up to 80 random control pairs. Pairs lacking sufficient cell support were removed. Strict and relaxed support exports from the same seed were alternative views, not independent runs; aggregation retained the strict row when both existed. The final panel contained 225 unique pairs from 65 source genes: 108 DoRothEA-listed, 54 TRRUST-listed, 133 listed in their union, and 92 unlisted in both. Because references entered candidate construction, this panel cannot estimate genome-wide prevalence, discovery precision, or population AUPR.

We compared three score families:

1. **Attention score:** mean source-target attention across the four environments after averaging model layers and heads.
2. **Model-intervention score:** mean across environments of the absolute target-output change after setting the source expression value to zero. We retain "causal" only in machine-readable column names for compatibility; the manuscript uses "model intervention."
3. **Invariance score:** the mean absolute intervention effect multiplied by sign consistency, an exponential penalty for cross-environment coefficient of variation, and an uncertainty penalty:
$$
S_{\mathrm{inv}}
=
\overline{|\Delta|}
\,
f_{\mathrm{sign}}
\,
\exp(-\mathrm{CV}_{|\Delta|})
\,
\left[1+\overline{\frac{\mathrm{SE}(\Delta)}{|\Delta|}}\right]^{-1}.
$$
This score rewards a large, directionally consistent model response across environments. It does not establish an invariant biological mechanism.

## 3.4 Cell-level model-effect size and idealized design calculation

For cell $i$, source-target pair $e$, and environment $h$, let
$$
\Delta_{ie h}
=
Y_{ie h}^{(\mathrm{source}=0)}
-
Y_{ie h}^{(\mathrm{observed})},
$$
where $Y$ is the model target output reduced by its configured mean operation. The intervention used value ablation to zero, up to 8 cells per edge, and no representation patching. We collected valid ablation records with at least 3 cells and positive across-cell effect standard deviation from 20 seed-by-environment files. Effects were aggregated by the median across available seeds for each edge-environment combination, yielding 1,032 edge-environment estimates from 419 unique edges.

The raw paired standardized magnitude is $d=|\bar{\Delta}|/s_{\Delta}$. Because each estimate used only 3--8 cells, we applied the one-sample small-sample correction
$$
g=J(\nu)d,\quad
J(\nu)=
\frac{\Gamma(\nu/2)}
{\sqrt{\nu/2}\,\Gamma((\nu-1)/2)},
\quad \nu=n-1.
$$
The resulting $g$ quantifies a model-output shift in within-cell standard-deviation units.

For a planning scenario with $m$ simultaneous two-sided edge tests, family-wise level $\alpha=0.05$, target power $1-\beta=0.8$, and optional tail inflation $\tau$, we report
$$
n_{\mathrm{cell}}
=
\left\lceil
\left[
\frac{\tau\left\{
z_{1-\alpha/(2m)}+z_{1-\beta}
\right\}}
{g}
\right]^2
\right\rceil.
$$
This is a normal-approximation, Bonferroni-controlled number of independent cells **per edge**. It assumes a fixed effect, independent cells, no donor clustering, and no uncertainty in $g$. It is therefore an idealized model-effect design calculation, not a biological identifiability bound and not a recommendation for an experiment.

## 3.5 Reference concordance and source-cluster uncertainty

For each score, we computed Cohen's $d$ between union-listed and union-unlisted pairs. Uncertainty was estimated by 4,000 source-cluster bootstrap draws: source genes, rather than edge rows, were sampled with replacement, preserving all target edges attached to a sampled source. The 2.5th and 97.5th percentiles form descriptive 95% intervals. Because the candidate panel is reference-enriched, these quantities describe only conditional separation inside this panel.

To test asymmetric cross-reference concordance, we defined two tasks: predicting DoRothEA membership among non-TRRUST pairs (171 edges, 79 positives) and predicting TRRUST membership among non-DoRothEA pairs (117 edges, 25 positives). AUPR and AUROC were compared with 2,000 label permutations **within source**, preserving each source's positive count. A source-degree ranker was included as a trivial structural baseline. AUPR was interpreted relative to task prevalence.

## 3.6 Curation-structure models

Predictable reference membership does not prove missing-not-at-random labeling because true uncurated edges are latent. We therefore use the neutral term **structured curation**. Among the 133 union-listed pairs, we modeled membership in each reference using five feature sets: model scores; source and target degree; metadata from the other reference; scores plus topology; and all features. Logistic regression used standardized features, $L_2$ regularization ($C=1$), and the liblinear solver. Evaluation used 20 repeats of five-fold stratified group cross-validation, grouping by source so a transcription factor could not appear in both train and test folds. We report mean out-of-fold AUPR/AUROC and the range across repeats. The other-reference feature set is not a deployable predictor; it is a diagnostic showing how strongly curation systems overlap.

We deliberately exclude propensity-corrected precision. A classifier for observed reference membership estimates neither the probability that a true edge is curated nor the probability that an unlisted edge is true. Weighting by that classifier would not identify complete-truth precision.

## 3.7 Perturbation-derived response labels

For each perturbation source with at least 20 perturbed cells, we compared mean expression with control cells and selected up to 2,000 targets with the largest absolute shifts. These broad high-recall labels were intersected with the 225-edge panel. Overlap was 9 Adamson edges (4 labeled), 30 Dixit 13-day edges (10 labeled), and 30 Dixit 7-day edges (11 labeled); no Shifrut source overlapped the panel.

For each dataset and score family, we computed AUPR and AUROC. Null labels were permuted within source 2,000 times. Top-$k$ overlap at $k=10$ and $20$ used a source-matched null that sampled without replacement from all eligible candidates, including the observed top edges. This corrects a common implementation error in which excluding observed edges makes the null artificially weak. The sparse overlap and permissive response-label definition preclude a strong positive validation claim even if a raw metric appears large.

A second set of targeted candidate panels was assembled from the same perturbation-response tables, producing 190--1,143 pairs per cohort and response-label prevalences of 0.54--0.88. Because perturbation responses entered candidate construction, these panels were analyzed only as circular design audits. Their source-stratified permutation family contained four tests.

## 3.8 Cell-state, pathway, and stability falsification tests

A T-cell marker set was derived within the Tabula Sapiens immune subset by contrasting mean expression in cell types whose annotations matched T-cell, thymocyte, regulatory-T, CD4, CD8, or NK-T labels against other immune cells. Up to 2,000 genes with positive log-transformed fold change were retained. Enrichment of perturbation-labeled targets was tested in the pooled targeted panel and four cohorts using 3,000 permutations and hypergeometric checks.

Gene Ontology enrichment used each cohort's measured gene universe and one-sided hypergeometric screening. The 50 leading terms in each of four cohorts and the pooled panel were then tested using 3,000 source-matched permutations that preserved the number of positive edges per source. These 250 source-aware tests, rather than raw hypergeometric values, define the pathway evidence family.

Run-level stability was summarized only for edges repeated across at least two seed runs. Strict support required at least 3 cells in every environment; a relaxed view required at least 1. Attention matrices were reused across the causal-seed runs, so attention stability is not comparable with seed-varying intervention stability. We report this design asymmetry rather than treating zero attention variance as evidence of robustness.

## 3.9 Multiplicity and claim grading

BH correction was applied separately to prespecified families with distinct scientific questions: 6 cross-reference AUPR tests, 6 cross-reference AUROC tests, 9 perturbation AUPR tests, 9 perturbation AUROC tests, 12 top-$k$ overlap tests, 4 targeted-panel tests, 5 cell-state permutation tests, 5 cell-state hypergeometric tests, and 250 source-matched pathway tests (50 within each scope). A finding is called supported only when its corrected $q<0.05$. Raw $p$-values are not used to rescue a null family.

# 4. Results

## 4.1 Cell-level model effects can be detectable while edge/reference separation is weak

Across the 1,032 aggregated edge-environment estimates, the bias-corrected standardized intervention magnitude had median $g=1.797$, lower quartile $0.913$, tenth percentile $0.396$, and fifth percentile $0.207$. The distribution was broad in all four environments (Figure 1B). This shows that setting a source input to zero often changes the model's target output by a sizeable fraction of its across-cell variation. It establishes internal model dependence under a specific ablation; it does not establish that the source regulates the target in a cell.

In contrast, the same score families weakly separated union-listed from union-unlisted pairs (Figure 1A). Attention yielded $d=0.098$ with source-cluster interval $[-0.174,0.299]$; model intervention yielded $d=0.153$, $[-0.072,0.353]$; and invariance yielded $d=0.155$, $[-0.112,0.399]$. Every interval crossed zero. The point estimates are compatible with small positive conditional separation, but the panel does not provide robust evidence that any score identifies reference membership after source dependence is acknowledged.

![**Detecting a model response is not identifying a regulatory edge.** **A**, Cohen's $d$ between union-listed and union-unlisted pairs in the 225-edge case-study panel; horizontal bars are 95% source-cluster bootstrap intervals from 4,000 draws. All intervals cross zero. **B**, distributions of bias-corrected within-cell model-intervention effects across valid edge-environment combinations; boxes show interquartile ranges, orange lines show medians, whiskers use the conventional 1.5-IQR rule, and outliers are omitted only from display. The joint result separates two estimands: a model response can be large while reference concordance remains weak.](figures/final_construct_separation.png){width=100%}

The cell calculation makes the distinction concrete. At $m=225$ simultaneous tests and $\tau=1$, the median effect implies 7 independent cells per edge, the lower-quartile effect 25, the tenth-percentile effect 132, and the fifth-percentile effect 482. At a hypothetical $m=2{,}503{,}651{,}332$, these become 18, 69, 365, and 1,336 cells. Setting $\tau=1.5$ multiplies the requirements by approximately 2.25; for example, the fifth-percentile requirement at 225 tests rises from 482 to 1,085. These numbers are useful for model-intervention planning precisely because their unit is explicit. They say nothing about how many cells would be needed to prove a direct biological regulatory mechanism.

## 4.2 Source-aware cross-reference results are asymmetric and structurally confounded

In the DoRothEA-among-non-TRRUST task, prevalence was 0.462. AUPR was 0.489 for attention ($q=0.332$), 0.534 for model intervention ($q=0.016$), and 0.549 for invariance ($q=0.015$). Thus two within-source permutation tests survived BH correction. However, the source-hub baseline reached AUPR 0.654, higher than every model score (Figure 2A). The corrected result is therefore limited: model-intervention and invariance rankings are nonrandom under the source-preserving null, but they do not outperform a simple structural confounder.

The reverse task had prevalence 0.214. Attention, model intervention, and invariance reached AUPRs 0.304, 0.330, and 0.308, respectively, all above the source-hub AUPR of 0.173. None survived the six-test AUPR correction ($q=0.154,0.071,0.071$; Figure 2B). The two directions therefore do not provide reciprocal validation. They instead show that reference concordance depends on which database defines the condition, the task prevalence, and source structure.

## 4.3 Positive-looking perturbation metrics disappear under source-aware inference

Sparse-overlap perturbation metrics initially appeared encouraging. Attention AUPR was 0.750 in Adamson, 0.478 in Dixit 13-day, and 0.671 in Dixit 7-day, compared with prevalences 0.444, 0.333, and 0.367. Yet these estimates were based on only 9, 30, and 30 edges. Under within-source permutations and BH correction, none of the nine score-by-dataset AUPR tests was supported (minimum $q=0.510$); none of nine AUROC tests was supported (minimum $q=0.540$). Likewise, none of twelve source-matched top-$k$ tests survived correction (minimum $q=0.829$). Shifrut had zero overlapping sources and therefore contributed no independent ranking test.

![**Source structure and multiplicity change the validation conclusion.** **A-B**, conditional cross-reference AUPR. Dotted lines show task prevalence, dashed lines show the source-hub baseline, and labels show BH-adjusted within-source permutation $q$-values. The two corrected DoRothEA-direction results remain below the hub baseline; the reverse direction does not survive correction. **C**, AUPR minus label prevalence for three perturbation cohorts with candidate overlap. Positive visual lift is not inferential support: all nine AUPR tests have BH $q\geq0.51$. Colors consistently denote attention (blue), model intervention (orange), and invariance (green).](figures/final_reference_perturbation_audit.png){width=100%}

This is not evidence that the apparent lifts are exactly zero. It is evidence that the available overlap cannot distinguish them from source composition with adequate multiplicity control. The corrected conclusion is therefore "insufficient perturbation support," not "validated edge recovery."

## 4.4 Reference membership is structured, but model scores do not explain that structure

Grouped curation models exposed a second reason not to interpret reference absence as a negative. Among union-listed pairs, DoRothEA membership prevalence was 0.812. The score-only model had mean out-of-fold AUPR 0.744, below prevalence. Topology alone reached 0.930, metadata from TRRUST reached 0.957, and all features reached 0.975. TRRUST membership prevalence was 0.406; score-only AUPR was 0.360, topology 0.606, DoRothEA metadata 0.663, and all features 0.707 (Figure 3A). These values were obtained with source-grouped folds, so they are not explained simply by placing the same source in training and testing.

The result supports structured curation, not an estimate of the complete biological truth. Topology and cross-reference overlap predict which union-listed pairs appear in each resource, while model scores alone perform at or below prevalence. Consequently, an unlisted edge and a low-scoring edge cannot be combined into a well-defined biological negative class, and a reference-membership propensity cannot validly "correct" precision.

![**Curation uncertainty, not only sampling error, limits edge claims.** **A**, mean out-of-fold AUPR from 20 repeats of source-grouped five-fold logistic regression; error bars show the minimum and maximum across repeats, and dotted horizontal lines show task prevalence. Model scores alone are below prevalence, whereas topology and overlap with the other reference predict membership. **B**, idealized independent cells per edge for the median, 25th-, 10th-, and 5th-percentile within-cell model effects as the number of simultaneous Bonferroni-corrected tests increases. The curves quantify model-effect detectability, not regulatory-edge truth.](figures/final_curation_cell_requirements.png){width=100%}

## 4.5 Circular targeted panels and biological enrichment tests provide no independent support

The targeted perturbation panels illustrate candidate-selection leakage. Their response-label prevalences were 0.542 (Adamson), 0.882 (Dixit 13-day), 0.683 (Dixit 7-day), and 0.868 (Shifrut). Model-intervention AUPR divided by prevalence ranged only from 0.964 to 1.005. All four source-stratified tests had BH $q=0.981$. Because perturbation-responsive targets were used to build these panels, even a positive result would not have been prospective validation; the null result mainly demonstrates how a high-prevalence candidate design removes discriminative headroom.

The pooled T-cell marker test had a raw permutation $p=0.031$, but its BH-adjusted value was $q=0.155$. No cohort or pooled cell-state test survived correction (0 of 5). Raw hypergeometric pathway analyses highlighted broad translation and RNA-related terms, but those signals vanished when source-specific positive counts were preserved: 0 of 250 source-matched GO tests had $q<0.05$. Thus no pathway, marker program, or cell state is established by the present edge scores. The source-aware null indicates that apparent pathway coherence is explained by which perturbation sources and targets entered the panels, not by a specific recovered mechanism.

## 4.6 Stability is estimable only for a small, asymmetric subset

Only 7 edges repeated across strict runs and 22 across relaxed runs. For strict edges, median coefficient of variation was 0.146 for model-intervention scores and 0.187 for invariance scores; relaxed values were 0.097 and 0.158. Attention had median coefficient of variation zero because the same precomputed attention matrices were reused across causal-seed runs. This is a pipeline design artifact, not evidence that attention is more stable. The small repeated set cannot characterize panel-wide stability, and no stability result is used to support biological identification.

| Analysis | Corrected result | Allowed claim |
|:--|:--|:--|
| Union-listed vs unlisted separation | All 3 source-cluster intervals cross 0 | No robust reference separation |
| Conditional cross-reference AUPR | 2/6 tests at $q<0.05$, one task only; hub baseline is stronger | Limited, structurally confounded concordance |
| Perturbation AUPR | 0/9 tests at $q<0.05$ | No corrected perturbation support |
| Source-matched top-$k$ | 0/12 tests at $q<0.05$ | No enriched top-ranked set |
| Targeted circular panels | 0/4 tests at $q<0.05$ | Design audit only |
| Cell-state enrichment | 0/5 tests at $q<0.05$ | No T-cell-state support |
| Source-matched pathways | 0/250 tests at $q<0.05$ | No pathway discovery |

**Table 2. Claim-to-evidence summary.** The table reports complete prespecified test families. The two positive cross-reference tests do not establish biological regulation because their direction is better ranked by source hubness and both references are incomplete.

# 5. Biological Interpretation

The biological interpretation is a boundary condition rather than a named pathway. A transcriptomic foundation model is trained to predict or organize expression patterns. If source and target genes co-occur in cell states, respond to a common regulator, or occupy related pretraining contexts, source ablation can change the target output even when the source does not directly regulate the target. A large within-cell model effect therefore shows computational dependence. It is valuable for tracing how the model uses expression context, but it should not be relabeled as a transcription-factor intervention in a living cell.

The perturbation tests provide the relevant falsification attempt. Adamson, Dixit, and Shifrut interrogate different biological systems: an unfolded-protein-response screen, K562 transcription-factor perturbations at two time points, and primary T-cell immune-function screens [@adamson2016multiplexed; @dixit2016perturbseq; @shifrut2018screens]. If the edge scores encoded broadly transferable regulation, high-scoring pairs should preferentially overlap strong transcriptional responses after preserving source identity. That pattern was not resolved. The null result can arise from weak regulatory information, context mismatch, indirect-response labels, sparse source overlap, measurement noise, or all of these. It rules out a broad positive claim but does not prove that every scored edge is biologically irrelevant.

The source-matched GO result further constrains interpretation. Translation and RNA-related terms looked enriched under ordinary hypergeometric backgrounds, but they disappeared when the null retained how many positives came from each source. This means those terms tracked candidate composition. No specific biological program should be narrated from them. The correct follow-up is to preregister source-target pairs before observing perturbation responses, measure them in a matching biological context, and test against source-matched expression and hub baselines.

A falsifiable hypothesis remains: **after candidate selection independent of validation labels, model-intervention scores will add predictive value beyond source degree, target expression, and gene-level response priors for perturbation-responsive targets in a matched cell system.** Evidence for this hypothesis would require a held-out donor-aware cohort, nontrivial source overlap, a preregistered score and threshold, and corrected performance above those baselines. Failure under that design would strengthen the conclusion that the intervention score primarily reflects model computation rather than transferable regulatory structure.

# 6. Discussion

## 6.1 What the audit changes

The principal correction is conceptual and statistical. Cross-edge Cohen's $d$ cannot be inserted into a cell-level power equation because edges and cells are different sampling units. By estimating a paired within-cell model effect, the revised calculation now has a defensible unit. Its interpretation is intentionally narrower: how many independent cells would be needed to detect a target-output response to source ablation under an idealized model test. This is useful for designing mechanistic model experiments, but it does not quantify how many cells identify a biological edge.

The second correction concerns null structure. Transcription factors differ sharply in degree, curation coverage, and perturbation representation. Global shuffling breaks those properties and can make source composition look like predictive signal. Within-source permutations changed the perturbation conclusion: positive-looking AUPR lifts and top-$k$ overlaps no longer survived correction. The result illustrates why a null model is part of the biological question, not merely a technical detail.

The third correction concerns missing labels. The curation models show that reference membership is highly predictable from topology and the other database, but this does not identify a missingness mechanism relative to latent truth. Calling the pattern "empirical MNAR" would require observing or modeling true edges that are absent from the references. Likewise, inverse-probability weighting would require valid inclusion probabilities for true edges. Removing those claims is more scientifically defensible than reporting a numerically "corrected" precision with no identified target.

## 6.2 Relation to mechanistic interpretability

The findings align with a broader interpretability principle: faithfulness to model computation and faithfulness to an external scientific mechanism are separate. Attention can be an incomplete explanation [@jain2019attention; @serrano2019interpretable], while intervention methods can be faithful to the model yet answer the wrong biological question. The present audit does not argue against model interventions. It argues for naming their estimand. In-model ablation is strong evidence that a model output depends on an input under the tested representation. It becomes biological evidence only when an external design links that dependence to a cellular intervention and excludes plausible shortcuts.

The analysis also connects prior single-cell findings. Organized representations and interpretable programs can coexist with limited edge-level regulatory logic [@kendiukhov2026saeprograms; @kendiukhov2026saeatlas]. Redundant, heavy-tailed internal architectures can create hub-like score structure [@kendiukhov2026exhaustive]. Ranking instability across protocol choices means that reference and candidate definitions must be treated as experimental factors [@kendiukhov2026ranking]. The current paper adds a formal sampling-unit and source-null perspective to those observations.

## 6.3 Limitations

First, the 225-edge panel is reference-enriched by design. It supports a conditional audit, not a genome-wide performance estimate. A random or prospectively specified candidate universe is required for discovery claims.

Second, the cell-level effects use at most 8 cells per edge in each run. The Hedges correction reduces small-sample bias, but the design equation treats the estimated effect as fixed and omits its uncertainty, donor clustering, repeated cells across edges, and checkpoint uncertainty. The reported counts are scenarios, not guarantees.

Third, source-cluster bootstrap intervals account for shared sources but not all dependencies among targets, environments, or references. With only 65 source clusters, interval endpoints remain approximate.

Fourth, DoRothEA and TRRUST aggregate evidence across contexts and are incomplete. Conditional cross-reference agreement can reflect shared literature, common curation priorities, or hub genes rather than transferable regulation. The strong performance of other-reference metadata makes that concern concrete.

Fifth, perturbation labels are based on large absolute expression shifts and do not distinguish direct transcriptional regulation from downstream response. Candidate overlap is sparse (9--30 edges per evaluable cohort), Shifrut has no overlap with the core panel, and the datasets differ from the model environments. These limitations lower power and external comparability. They are reasons to withhold a positive claim, not to reinterpret null tests as proof of absence.

Sixth, stability is underpowered and asymmetric. The attention extraction was reused across model-intervention seeds, and only 7 strict edges repeated. A full stability study would vary cell samples, preprocessing seeds, model checkpoints, intervention baselines, and attention extraction together.

Finally, the analysis concerns one scGPT checkpoint. Other architectures or fine-tuned models may encode different dependencies. The audit protocol generalizes; the empirical values do not.

## 6.4 What would change the conclusion

A result would materially change the present conclusion if it met four conditions. Candidates would be fixed before perturbation outcomes were inspected; the validation system would match the modeled cell context; source identity, donor, and batch would be preserved in splits and nulls; and model scores would improve corrected out-of-sample AUPR over source degree, target expression, and gene-level baselines. Replication across at least two independent donors or cohorts would then support a transferable regulatory-ranking claim. Direct edge identification would still require temporal or molecular evidence capable of separating direct from downstream effects.

# 7. Conclusion

A detectable response to an intervention on a single-cell foundation model is not, by itself, an identified gene-regulatory edge. In this scGPT audit, within-cell model effects were often large enough to detect under idealized calculations, but attention, model-intervention, and invariance scores weakly separated reference-listed from unlisted pairs and did not survive source-aware perturbation validation. Reference membership was dominated by topology and cross-reference structure, and no pathway or cell-state result survived corrected source-aware tests.

The practical recommendation is simple: state the estimand, match the sampling unit to the power calculation, disclose candidate enrichment, preserve source structure in nulls and splits, correct complete test families, and reserve biological causal language for external interventions that support it. These safeguards turn model-internal scores into testable hypotheses without confusing computational dependence with regulation.

# Data and Code Availability

All code, derived analysis tables, statistical tests, figure-generation pipelines, configuration summaries, dataset access instructions, and the final manuscript are publicly available at [https://github.com/Biodyn-AI/grn-identifiability-bounds](https://github.com/Biodyn-AI/grn-identifiability-bounds). The repository README provides a clean-environment command for regenerating all main figures from released derived tables and documents the upstream public dataset accessions. No controlled human-level metadata are redistributed.

# Declarations

**Ethics approval and consent to participate.** This study reanalyzes publicly released, de-identified datasets and performs interventions on a computational model. No new human participants were recruited.

**Consent for publication.** Not applicable.

**Competing interests.** The author declares no competing interests.

**Funding.** No specific funding was received for this study.

**Author contributions.** I.K. conceived the study, implemented the analyses, performed the audit, interpreted the results, and wrote the manuscript.

\newpage

# Supplementary Information

## S1. Exact inferential families

| Family | Number of tests | Null or uncertainty unit | Correction |
|:--|--:|:--|:--|
| Union score separation | 3 descriptive effects | Source-cluster bootstrap | 95% percentile interval |
| Cross-reference AUPR | 6 | Labels permuted within source | BH across 6 |
| Cross-reference AUROC | 6 | Labels permuted within source | BH across 6 |
| Perturbation AUPR | 9 | Labels permuted within source | BH across 9 |
| Perturbation AUROC | 9 | Labels permuted within source | BH across 9 |
| Perturbation top-$k$ | 12 | Candidate sampling matched by source | BH across 12 |
| Circular targeted panels | 4 | Labels permuted within source | BH across 4 |
| T-cell marker permutation | 5 | Targets sampled from panel background | BH across 5 |
| T-cell marker hypergeometric | 5 | Panel target universe | BH across 5 |
| GO pathway | 250 | Positive counts preserved per source | BH within each 50-term scope |

**Supplementary Table S1. Multiple-testing ledger.** Families were defined by scientific question and metric. No raw $p$-value is interpreted as a positive finding when its family-level $q$-value is null.

## S2. Cell-level effect scenarios

| Effect quantile | Corrected $g$ | Cells/edge, $m=225$ | Cells/edge, $m=12{,}000$ | Cells/edge, $m=2.50\times10^9$ |
|:--|--:|--:|--:|--:|
| 5th percentile | 0.207 | 482 | 695 | 1,336 |
| 10th percentile | 0.396 | 132 | 190 | 365 |
| 25th percentile | 0.913 | 25 | 36 | 69 |
| Median | 1.797 | 7 | 10 | 18 |

**Supplementary Table S2. Idealized paired-cell requirements.** Values use two-sided Bonferroni family-wise $\alpha=0.05$, target power 0.8, and $\tau=1$. They detect a model-output change and do not identify a biological edge.

## S3. Complete perturbation audit

| Dataset | Candidate edges | Positive labels | Attention AUPR | Intervention AUPR | Invariance AUPR | Minimum BH $q$ |
|:--|--:|--:|--:|--:|--:|--:|
| Adamson | 9 | 4 | 0.750 | 0.650 | 0.636 | 0.510 |
| Dixit 13-day | 30 | 10 | 0.478 | 0.368 | 0.371 | 0.510 |
| Dixit 7-day | 30 | 11 | 0.671 | 0.401 | 0.407 | 0.510 |

**Supplementary Table S3. Perturbation AUPR by score family.** The last column is the minimum BH-adjusted AUPR value within the complete nine-test family, not a dataset-specific correction. Shifrut is absent because no source overlapped the core panel.

## S4. Reproducibility and validity checklist

The released package includes immutable derived tables for every value in the manuscript, source code for the corrected source-aware statistics, tests for the paired-effect unit and permutation invariants, a figure-only regeneration command, environment specifications, dataset accession notes, a reference-verification ledger, and checksums. Strict and relaxed seed exports are not double-counted: one seed-edge observation enters the primary aggregate, with strict support preferred when both views exist.

The following interpretations are prohibited by the evidence: treating unlisted pairs as true negatives; describing the 225-edge case study as genome-wide discovery evaluation; calling the model-intervention score a biological causal effect; calling curation predictability empirical MNAR; reporting propensity-weighted precision as complete-truth precision; calling targeted perturbation panels prospective validation; or naming a pathway or cell state as recovered.

## S5. Reviewer-facing reporting checklist

A regulatory-edge claim derived from model internals should report: the model checkpoint and input intervention; the output whose change is measured; the cell, donor, edge, and dataset sampling units; candidate construction before label access; reference version and the meaning of reference absence; source-aware uncertainty and nulls; complete multiplicity families; gene-level and hub baselines; independent perturbation overlap; whether candidate selection used validation outcomes; stability across cell samples and checkpoints; and the exact boundary between model faithfulness and biological causality.

# References

\small
