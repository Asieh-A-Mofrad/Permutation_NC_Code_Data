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
| paper_multiseed_10seeds | Historical common-load recall |
| paper_multiseed_low_load_10seeds | Historical variable-prefix order |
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
| schedule_decoder_comparison_10seeds | Historical decoder comparison |

Historical studies use seeds 0--9, 20 stored-query trials sampled with
replacement; the ambiguity diagnostic uses 12 stored-sequence probes. New
all-query and held-out studies are separate, not silent replacements.
See `validation/revision_validation/README.md` for their full protocols.
The frozen development-selected rule is 0123 -> 2031; held-out seeds are 10--29.

## Revision Reruns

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
Static validation also reads the original per-seed static budget files shipped
here. Random ties and one noise realization per query remain part of the protocol.

To regenerate checked table fragments and statistics from the archived data:
`python validation/summarize_revision_validation.py`. This writes into
`validation/revision_validation/`, not `reruns/`. Run the manifest verifier
before and after; review changed files rather than silently accepting them.

## Original Experiments

Each original runner has `--help`; use its stored configuration above and direct
new outputs into `reruns/`. Examples in the plotting environment:

```sh
python experiments/run_multiseed_batch.py --vary num_sequences --values 10,20,30,40,50 --seeds 0,1,2,3,4,5,6,7,8,9 --c1 10 --c2 4 --k 3 --sequence-length 80 --retrieval-order 6 --trials 20 --output-dir reruns/load
python experiments/run_permutation_ablation.py --num-sequences 30 --trials 20 --probe-trials 12 --seeds 0,1,2,3,4,5,6,7,8,9 --output-dir reruns/ablation
```

Other runners: `run_fixed_budget_comparison.py`,
`run_fixed_budget_hyper_memory.py`, `run_fixed_budget_clique_modular.py`,
`run_noisy_cue_experiment.py`, and `run_schedule_decoder_comparison.py`.
The explore implementation includes the complete-assignment fallback fix.
Historical measurements are preserved; the revised held-out study is the
preferred check of the corrected decoder.

## Manuscript and Figures

The separate paper repository contains `review/check_manuscript.py` and
`figures/editable/` generators. Figure generation uses Matplotlib 3.9.4,
NumPy 2.0.2, and Arial; fallback fonts can change layout. Compile with Tectonic.
The paper includes matching table fragments and data exports. Validation
runners in this repository are self-contained and do not require the manuscript
checkout.

## Integrity and Limits

`ARTIFACT_MANIFEST.json` records SHA-256 digests of tracked package files except
itself. Verify using `python tools/artifact_manifest.py verify`. This checks
integrity, not scientific correctness or GitHub visibility. Ignored environments,
caches, notes, and drafts are not hashed. Git supplies source commit IDs.

No controlled benchmark environment, container image, full historical lock file,
or public DOI is claimed. Archive a reviewed release, with both paper and code
commit IDs and agreed reuse terms, before submission.
