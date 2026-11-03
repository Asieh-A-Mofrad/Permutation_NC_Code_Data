# Permutation NC: Code and Data

Implementation and synthetic experiment outputs accompanying
*Cue-Routed Modular Nested Clique-Tournament Memories with Permutation Schedules*
by Asieh Abolpour Mofrad and Samaneh Abolpour Mofrad.

The package contains the model implementation, experiment configurations,
per-seed measurements, and validation tools. No archival DOI has been assigned.

The separate manuscript repository is
[Permutation_NC_Paper](https://github.com/Asieh-A-Mofrad/Permutation_NC_Paper).
It contains the LaTeX source, bibliography, and editable figure sources.

## Contents

- `src/nested_permutation_repo/`: models, data generation, evaluation, memory
  banks, and structural diagnostics.
- `tests/`: regression tests for typed edges, masking, and explore fallback.
- `experiments/`: original experiment entry points.
- `experiments/results/`: fourteen reported ten-seed study directories, including
  configurations, per-seed measurements, and aggregates.
- `validation/`: validation runners, tests, development exports, and per-seed data.
- `REPRODUCIBILITY.md`: protocols, data map, and rerun commands.

Older three-seed runs, exploratory studies, smoke tests, environments, personal
notes, and old manuscript copies are excluded from the versioned package.
All reported inputs are synthetic; no participant or third-party text datasets
are included. Inputs are regenerated from recorded seeds and settings. CSVs
record per-seed measurements, not every retrieved sequence. Timing fields are
uncontrolled observations, not benchmarks.

## Environment and Checks

Validation used Python 3.12.14 and NetworkX 3.2.1. The full historical environment
was not frozen at execution time. These pins record direct replay dependencies,
not a claim of identical historical system environments.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
PYTHONPATH=src python -m unittest discover -s tests -v
python validation/test_revision_validation.py -v
python validation/run_revision_validation.py checks
python tools/check_public_package.py
python tools/artifact_manifest.py verify
```

The validation runner automatically locates this repository's `src/`.
Plotting and original experiment runners additionally require
`python -m pip install -r requirements-plots.txt`. An editable package install is
optional: `python -m pip install --no-deps -e .`.

## Interpretation

These are associative recall experiments on stored sequences, not generalization
or downstream prediction. Independent seeds support broad balanced-routing
improvements over identity, but not superiority of the frozen searched schedule
over cyclic shift. Homogeneous controls show that sharding accounts for much
of the mixed bank's gain.

## Rights and Contact

Correspondence: Asieh.Mofrad@uib.no.
Code licensing and data reuse terms have not yet been specified.
Repository access alone does not grant an open-source license.
