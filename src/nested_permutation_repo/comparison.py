from __future__ import annotations

import random
from pathlib import Path

from .data import generate_learning_set
from .evaluation import (
    ComparisonResult,
    build_comparison_result,
    evaluate_model,
    write_comparison_result,
)
from .models import NestedModelConfig, NestedPermutationModel, NestedTournamentModel


def run_comparison(
    config: NestedModelConfig,
    num_sequences: int,
    trials: int,
    seed: int,
) -> ComparisonResult:
    """Run one matched comparison between baseline and permutation models."""

    learning_set = generate_learning_set(
        num_sequences=num_sequences,
        config=config,
        seed=seed,
        unique_on_cue=True,
    )

    baseline_model = NestedTournamentModel(config, rng=random.Random(seed))
    permutation_model = NestedPermutationModel(config, rng=random.Random(seed))

    baseline_eval = evaluate_model(
        name="nested_tournament",
        model=baseline_model,
        learning_set=learning_set,
        config=config,
        trials=trials,
        seed=seed,
    )
    permutation_eval = evaluate_model(
        name="nested_permutation",
        model=permutation_model,
        learning_set=learning_set,
        config=config,
        trials=trials,
        seed=seed,
    )

    return build_comparison_result(
        config=config,
        baseline=baseline_eval,
        permutation=permutation_eval,
        seed=seed,
    )


def run_and_write_comparison(
    config: NestedModelConfig,
    num_sequences: int,
    trials: int,
    seed: int,
    output_path: str | Path,
) -> ComparisonResult:
    """Run one comparison and persist it as JSON."""

    result = run_comparison(
        config=config,
        num_sequences=num_sequences,
        trials=trials,
        seed=seed,
    )
    write_comparison_result(result, output_path)
    return result
