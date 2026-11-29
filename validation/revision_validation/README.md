# Supplementary Validation

These are completed synthetic validation outputs, not a new schedule search.
The original development data are retained in `../study_aggregates.json`
and `../schedule_summary.csv`. All new queries visit every stored sequence or
pattern once. A stochastic decoder still has random ties, and a noisy cue uses
one perturbation realization per stored query; full coverage is not an exact
expectation over decoder randomness or every possible noise mask.

## Fixed Protocols

- `heldout.csv`: all 576 effective two-block rules, winner decoding, seeds 10--29,
  M=30, plus cache/explore for identity, cyclic, and the frozen development-selected
  0123 -> 2031 rule. No test-seed winner is selected. The primary fixed comparison
  is searched-minus-cyclic winner SER. Standard configuration: c1=10, c2=4, k=3,
  L=80, r=6.
- `resource_sweep.csv`: six architectures, M=5,10,...,50, seeds 0--9. Three banks
  use four identity, two identity/two cyclic, or four cyclic modules. Single
  identity/cyclic models have 320 vertices; single identity with c1=40 has 1280,
  changes reuse, and leaves half its superclusters unvisited.
- `matched_budget.csv`: all three banks and the defined nested feedback (3+3)
  adaptation use the same per-seed single-identity budgets at M=10,20,30,40.
  Search loads 1--80 and select the largest satisfying the budget. Bank columns
  `owner_*_failures` count failed queries by their storing shard, not the selected
  module. They sum to the sequence-failure count in that row.
- `supplement.csv`: seeds 0--9, M=20. Fixed-horizon orders 3--7 share a seven-step
  exact prefix and score t=7,...,19. Matched perturbations use expected changed
  or masked fraction q=0,0.05,...,0.20, with probabilities transformed per type.
- `static_coverage.csv`: clique and nested-clique memories, all original baseline
  loads 10,20,30,40, seeds 0--9, bit masking, component masking, and component zero
  fill at nominal probability 0.3. All retained patterns are queried once; bank
  loads come from the original per-seed edge-budget search.
- `multiblock_proxies.csv`: deterministic enumeration of S4^2 and S3^3. The
  three-block study is a proxy check, not empirical recall data.
- `static_component_controls.json`: checked exports supporting the historical
  component-corruption CER table and equality of static budget counts.

The decoder random stream is reset by seed and query index. Perturbation streams
are separately fixed by the same pair. Uniform message generation rejects
duplicate sequence cue prefixes or duplicate complete static patterns.

The sampled-query development bank assigns identity/cyclic/identity/cyclic to
modules 0/1/2/3. Exhaustive-query controls assign identity/identity/cyclic/cyclic.
Round-robin sharding and remaining router ties depend on module index, so these
are not identical finite-seed graphs. The fixed-horizon controls score thirteen
suffix steps, compared with fourteen in the standard r=6 sequence study.
Sequence-bank cues are exact prefixes; noisy sequence-bank routing was not tested.

## Statistics and Resources

`summary.json` includes aggregate means/seed SDs and descriptive paired percentile
bootstrap intervals (10,000 memory-seed resamples, fixed bootstrap seed 20261103).
These are not independent-query intervals or multiplicity-adjusted hypothesis
tests across searched rules. Spearman correlations use average ranks for ties;
all-family and balanced-only results are reported separately. Related schedules
are not treated as 576 independent experimental replicates.

`edges` counts directed neuron pairs; `typed_edges` sums local and temporal labels.
They are equal in these regimes because the edge types occupy disjoint physical
supercluster pairs. `nodes` is allocated vertex count. Input/suffix bits per edge
and input bits per potential within-module pair are nominal ratios, not Shannon
capacity or guarantees of recovered information. Potential pairs sum n_m(n_m-1)
within modules and exclude cross-module slots. Threshold loads are finite-grid
operating points; a result reaching 50 is right-censored.

`support_calls`, `ambiguous_sets`, `rewinds`, and `lookahead_branches` are per-query
means. Support-call counts cover suffix candidate-set queries and simulated
suffix calls during search, not the separate prefix-refinement helper. `seconds` is an
uncontrolled wall-clock measurement from a concurrent run; it is not used as a
speed benchmark in the manuscript. There is no claim of router-first latency
savings: the measured bank implementation decodes all modules.

## Reproduction

Use Python 3.12.14 and NetworkX 3.2.1. The runner locates the implementation in
this repository's `src/` directory. An alternative implementation checkout can
be supplied using `--code-root`.

From this repository root (experiment outputs default to
`reruns/revision_validation/`; archived CSVs remain unchanged):

```sh
python validation/run_revision_validation.py checks
python validation/run_revision_validation.py heldout
python validation/run_revision_validation.py controls
python validation/run_revision_validation.py budget
python validation/run_revision_validation.py supplement
python validation/run_revision_validation.py proxies
python validation/run_revision_validation.py static
python validation/summarize_revision_validation.py
python validation/test_revision_validation.py -v
```

The static phase also reads the original per-seed budget files in the code
checkout. The summary regenerates manuscript table fragments from completed
CSVs; it refuses partial experiment outputs. The cached historical static export
allows later table regeneration without recopying those aggregate files.

Figure regeneration is self-contained in this repository and additionally
needs Matplotlib 3.9.4, NumPy 2.0.2, and Arial (or a font substitution).
Run the three generators listed in `figures/editable/README.md`; the validation
generator owns the held-out decoder plot. Generated images are not new data.
The manuscript and conceptual schematics are maintained separately.

Static zero-imputation measurements are retained in the archive. Their redundant
displayed rows are replaced by analytical CER=0.2625 and PER=0.97410927 because
all static symbols are clamped. Regenerating table layouts does not change the
archived measurements or `summary.json` statistics.
