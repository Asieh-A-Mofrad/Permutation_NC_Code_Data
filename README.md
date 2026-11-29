# Permutation NC: Code and Data

Implementation and synthetic experiment outputs accompanying
*Cue-Routed Modular Nested Clique-Tournament Memories with Permutation Schedules*
by Asieh Abolpour Mofrad and Samaneh Abolpour Mofrad.

The package contains the model implementation, experiment configurations,
per-seed measurements, validation tools, and numerical figure/table generators.
Version 0.1.0 is prepared for the first archival release. No archival DOI has
been assigned yet; cite the version actually used through `CITATION.cff`.

The manuscript source and conceptual schematics are maintained separately for
author collaboration. They are not required to run this package or regenerate
its numerical figures and tables.

## Contents

- `src/nested_permutation_repo/`: models, data generation, evaluation, memory
  banks, and structural diagnostics.
- `tests/`: regression tests for typed edges, masking, and explore fallback.
- `experiments/`: original experiment entry points.
- `experiments/results/`: fourteen reported ten-seed study directories, including
  configurations, per-seed measurements, and aggregates.
- `validation/`: validation runners, tests, development exports, and per-seed data.
- `figures/editable/`: numerical plot generators; generated PDF/PNG/SVG files
  are local outputs rather than additional measurements.
- `REPRODUCIBILITY.md`: protocols, data map, and rerun commands.
- `CITATION.cff`, `LICENSE`, and `LICENSE-DATA.md`: citation and reuse terms.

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
python validation/test_journal_tables.py -v
python validation/test_analysis_invariants.py -v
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
Software and accompanying documentation are distributed under the
[MIT License](LICENSE). Synthetic result data and generated table exports use
[CC BY 4.0](LICENSE-DATA.md). The citation metadata names both authors; no ORCID
or unpublished paper DOI has been inferred.
