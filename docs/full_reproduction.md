# Full reproduction protocol

## Reproduction tiers

The release distinguishes two tiers:

1. **Frozen-evidence reproduction** verifies all headline counts and regenerates every main figure from committed derived tables. This is the tested default in the root README.
2. **Full model recomputation** rebuilds the intervention and reference-concordance artifacts from public single-cell matrices and the scGPT checkpoint. This path is compute- and storage-intensive and depends on mutable third-party distributions.

The paper's evidential object is the frozen release. Full reruns should report upstream versions and can differ slightly when atlas, gene-symbol, or reference-network releases change.

## Environment

```bash
python -m venv .venv-full
source .venv-full/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-full.txt
python -m pip install -e reproduction_workspace/single_cell_mechinterp/external/scGPT
```

The final analysis used Python 3.11.9, NumPy 1.26.4, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.5.1, matplotlib 3.10.8, and PyTorch-compatible scGPT dependencies.

## Workspace contract

Download the assets listed in `docs/data_access.md`, then work from:

```bash
cd reproduction_workspace/single_cell_mechinterp
export PYTHONPATH=.
```

The four base YAML configs fix preprocessing, cell caps, token limits, and attention sampling. Base seed 42 uses `configs/invariant_causal_*.yaml`; intervention seeds 43, 44, 46, and 146 use the corresponding directories under `configs/invariant_multiseed/`. The multiseed configs deliberately reuse the base processed matrices and attention arrays while varying the intervention pair sample and random seed. This is why attention stability is not compared with causal-score stability in the paper.

## Per-environment model artifacts

First generate the shared processed matrix and attention array once for each of the four base environment configs:

```bash
python -m src.cli --config CONFIG.yaml prepare-data
python -m src.cli --config CONFIG.yaml extract-attention --batch-size 8
```

Then run model intervention for all 20 configs: four base seed-42 configs plus four environments for each of seeds 43, 44, 46, and 146.

```bash
python scripts/run_causal_interventions.py --config CONFIG.yaml --device DEVICE
```

`DEVICE` can be `cpu`, `cuda`, or `mps` if supported by the installed PyTorch build. Causal intervention runs checkpoint incrementally and resume by default. Do not rerun preprocessing or attention for the multiseed configs; their relative retain-list path is not used because they consume the frozen base artifacts.

The shared candidate panel can be rebuilt with `scripts/build_invariant_pairs.py`; its command-line interface requires one named processed matrix per environment and named DoRothEA/TRRUST reference files. The exact frozen pair lists are included in `configs/` and should be used when reproducing the paper rather than regenerating against newer annotation releases.

## Cross-environment aggregation

Use `scripts/analyze_invariant_causal_edges.py` with four named score files, processed matrices, attention matrices, and both reference files. Run strict aggregation with `--min-cells-per-env 3` and relaxed sensitivity aggregation with `--min-cells-per-env 1`. Use the seed matching each configuration and 1,000 permutations for the upstream edge-score build.

The project-level scripts then run from `reproduction_workspace/` in this order:

```bash
cd ..
python subproject_26_identifiability_bounds/implementation/run_identifiability_bounds_study.py
python subproject_26_identifiability_bounds/implementation/run_submission_gap_study.py
python subproject_26_identifiability_bounds/implementation/run_followup_identifiability_extensions.py
python subproject_26_identifiability_bounds/implementation/run_next_step_blockers.py
python subproject_26_identifiability_bounds/implementation/run_adversarial_revision_analysis.py
```

These scripts preserve the original artifact-path contract and write into `subproject_26_identifiability_bounds/outputs/`. The last pass computes the paired cell-level effect, grouped curation models, compact evidence table, and final figures.

## Integrity checks

Before comparing a full rerun with the frozen evidence, confirm:

- 20 causal score files exist, one for each of 5 seeds and 4 environments.
- Strict and relaxed rows are deduplicated within seed and edge before seed aggregation.
- Edge/reference bootstrap resampling is by transcription-factor source.
- Rank-label permutations occur within source.
- Curation models use grouped out-of-fold predictions, never in-sample probabilities.
- Perturbation, top-k, cell-state, and pathway tests retain their separate BH families.
- The candidate panel is described as reference-enriched and unlisted edges are not called biological negatives.

Finally, copy the newly generated final tables into a separate comparison directory and run `analysis/verify_results.py --tables-dir COMPARISON_DIRECTORY`. Do not overwrite the frozen release before reviewing all differences.
