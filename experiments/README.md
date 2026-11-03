# Experiments

Experiment runners use synthetic inputs and paired seeds to compare associative
recall of stored sequences or fixed patterns. Install the dependencies in
`requirements-plots.txt` before using these scripts. Each runner provides
`--help`; use `--output-dir reruns/<study>` to preserve the archived results.

| Runner | Experiment |
| --- | --- |
| compare_nested_models.py | One identity/cyclic sequence-memory comparison |
| run_batch_comparison.py | Single-seed parameter sweep |
| run_multiseed_batch.py | Multi-seed load or lookback sweep |
| run_fixed_budget_comparison.py | Single identity/cyclic directed-edge budgets |
| run_fixed_budget_hyper_memory.py | Homogeneous or mixed sequence-memory banks |
| run_fixed_budget_clique_modular.py | Flat or nested static memory banks |
| run_noisy_cue_experiment.py | Sequence bit flips, component zero fill, and masking |
| run_permutation_ablation.py | Development schedule enumeration and diagnostics |
| run_schedule_decoder_comparison.py | Development winner/cache/explore comparison |
| hyper_memory_demo.py | Small memory-bank example |

The independent held-out, fixed-horizon, common-resource, and full-coverage
controls are implemented in `../validation/run_revision_validation.py`.
That runner requires only the core dependencies.

Stored settings and per-seed outputs for fourteen reported studies are in
`results/`. The root `REPRODUCIBILITY.md` maps those directories to the
manuscript. Sampled-query and full-coverage experiments are distinct protocols;
their measurements must not be pooled as interchangeable replicates.

Zero fill replaces a component with the valid all-zero symbol. Masking represents
missing information. Neither the nominal rates nor the decoding tasks are
equivalent. Uncontrolled timing columns are retained for provenance, not as
performance benchmarks. Current manuscript figure generators are distributed
with the separate paper repository.
