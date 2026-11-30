# Reproducibility

## Verification

Use the environment and commands in README.md. Core tests need no plotting
libraries. The eight validation tests check archived CSVs and statistics, not the
full expensive schedule experiment. The "checks" phase runs small graph,
feedback, and decoding checks against the implementation.

## Data Map

All paths below are under `experiments/results/`. Each retains recorded
settings and per-seed outputs. Sweep settings are inside per-point
`*_multiseed.json` files rather than a top-level config.

| Directory | Manuscript use |
| --- | --- |
| paper_multiseed_10seeds | Sampled-query common-load recall |
| paper_multiseed_low_load_10seeds | Sampled-query variable-prefix order |
| paper_fixed_budget_under_10seeds | Identity versus cyclic edge budget |
| paper_fixed_budget_hyper_mixed_cue_controls_10seeds | Mixed-bank controls |
| paper_fixed_budget_hyper_perm_only_10seeds | Cyclic-only bank controls |
| paper_fixed_budget_clique_modular_er0p3_controls_10seeds | Flat static bit masking |
| paper_fixed_budget_nested_clique_modular_er0p3_controls_10seeds | Nested static bit masking |
| paper_fixed_budget_clique_modular_mask_component_er0p3_controls_10seeds | Flat component masking |
| paper_fixed_budget_clique_modular_zero_component_er0p3_controls_10seeds | Flat component zero fill |
| paper_fixed_budget_nested_clique_modular_mask_component_er0p3_controls_10seeds | Nested component masking |
| paper_fixed_budget_nested_clique_modular_zero_component_er0p3_controls_10seeds | Nested component zero fill |
| paper_noisy_cue_10seeds | Sequence bit flips, zero fill, and masking |
| permutation_ablation_main30_10seeds | Development schedules and diagnostics |
| schedule_decoder_comparison_10seeds | Sampled-query decoder comparison |

Sampled-query development studies use seeds 0--9 and twenty stored-query trials
with replacement; the ambiguity diagnostic uses twelve stored-sequence probes.
Exhaustive-query controls and held-out studies use separately reproducible
per-query random streams. They are distinct protocols, not identical repeated
measurements. Fixed-horizon controls additionally score thirteen suffix steps,
instead of fourteen at lookback six in the other sequence experiments.
See `validation/revision_validation/README.md` for their full protocols.
The frozen development-selected rule is 0123 -> 2031; held-out seeds are 10--29.

The sampled-query mixed-bank runner assigns identity/cyclic/identity/cyclic to
modules 0/1/2/3, respectively; exhaustive-query controls assign
identity/identity/cyclic/cyclic. Sharding is round-robin by module index and
remaining router ties use that order. These are the actual evaluated assignments,
not equivalent finite-seed graphs. Sequence-bank experiments use exact prefixes;
single-module masking results do not validate noisy sequence-bank routing.

## Exhaustive-Query Reruns

From the repository root in the pinned core environment:

```sh
python validation/run_revision_validation.py heldout
python validation/run_revision_validation.py controls
python validation/run_revision_validation.py budget
python validation/run_revision_validation.py supplement
python validation/run_revision_validation.py proxies
python validation/run_revision_validation.py static
```

Outputs default to `reruns/revision_validation/`, separate from the archived
data. Supply `--output-dir` to use another location. Held-out enumeration is
substantially more expensive than the checks. Each phase replaces its own CSV:
use a new directory when preserving prior reruns.
Static validation also reads the per-seed static budget files shipped
here. Random ties and one noise realization per query remain part of the protocol.

To regenerate checked table fragments and statistics from the archived data:
`python validation/summarize_revision_validation.py`. This writes into
`validation/revision_validation/`, not `reruns/`. Run the manifest verifier
before and after; review changed files rather than silently accepting them.

## Sampled-Query Experiments

Each experiment runner has `--help`; use its stored configuration above and direct
new outputs into `reruns/`. Examples in the plotting environment:

```sh
python experiments/run_multiseed_batch.py --vary num_sequences --values 10,20,30,40,50 --seeds 0,1,2,3,4,5,6,7,8,9 --c1 10 --c2 4 --k 3 --sequence-length 80 --retrieval-order 6 --trials 20 --output-dir reruns/load
python experiments/run_permutation_ablation.py --num-sequences 30 --trials 20 --probe-trials 12 --seeds 0,1,2,3,4,5,6,7,8,9 --output-dir reruns/ablation
```

Other runners: `run_fixed_budget_comparison.py`,
`run_fixed_budget_hyper_memory.py`, `run_fixed_budget_clique_modular.py`,
`run_noisy_cue_experiment.py`, and `run_schedule_decoder_comparison.py`.
Explore decoding uses a complete-assignment fallback when clique resolution
leaves candidates unresolved. The independent held-out study evaluates the
decoder on seeds 10--29.

## Manuscript and Figures

The numerical generators are included here and use only the archived inputs in
`validation/`. After installing `requirements-plots.txt`, run:

```sh
python figures/editable/generate_result_figures.py
python figures/editable/generate_schedule_figures.py
python figures/editable/generate_validation_figures.py
```

They use Matplotlib 3.9.4, NumPy 2.0.2, and Arial; fallback fonts can change
typography. PDF and PNG outputs are placed in `figures/`, with editable SVGs
beside the generators. Figure exports are ignored by Git. Conceptual schematics
and the LaTeX manuscript are maintained separately.

The matched-fraction noise plot uses exhaustive-query results at the same
q=0--0.20 fractions across all three conditions. Budget plots show retained
load M' as well as the reference load M. Static zero-imputation measurements
remain archived, but their redundant manuscript rows are replaced by analytical
CER=0.2625 and PER=0.97410927 because every static symbol is clamped.

The summarizer renders unscaled multipage table fragments from the archived
measurements and summary statistics. Validation runners are self-contained and
need no manuscript checkout.

## Integrity and Limits

`ARTIFACT_MANIFEST.json` records SHA-256 digests of tracked package files except
itself. Verify using `python tools/artifact_manifest.py verify`. This checks
integrity, not scientific correctness or GitHub visibility. Only versioned
package files are hashed. Git supplies source commit IDs.

No controlled benchmark environment, container image, or complete system lock
file is claimed. Software uses MIT; synthetic result data use CC BY 4.0 as
specified in `LICENSE-DATA.md`. Cite the frozen release rather than an evolving
default branch. Release `v0.1.0`, source commit
`eebf4a35fde25cdd4887e60a811e4b1ad043a2f5`, is archived at
[DOI: 10.5281/zenodo.24665517](https://doi.org/10.5281/zenodo.24665517).
