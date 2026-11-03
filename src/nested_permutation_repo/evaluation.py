from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

from .data import cue_from_message
from .models import NestedModelConfig


@dataclass(frozen=True, slots=True)
class ModelEvaluation:
    name: str
    num_sequences: int
    trials: int
    sequence_error_rate: float
    component_error_rate: float
    graph_edges: int
    learning_seconds: float
    average_retrieval_seconds: float


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    config: dict[str, Any]
    baseline: ModelEvaluation
    permutation: ModelEvaluation

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "baseline": asdict(self.baseline),
            "permutation": asdict(self.permutation),
        }


def count_component_errors(
    expected: Sequence[Sequence[int]],
    retrieved: Sequence[Sequence[int]],
    retrieval_order: int,
) -> int:
    errors = 0
    for time_step in range(retrieval_order, len(expected)):
        for expected_node, retrieved_node in zip(expected[time_step], retrieved[time_step]):
            if expected_node != retrieved_node:
                errors += 1
    return errors


def evaluate_model(
    name: str,
    model: Any,
    learning_set: Sequence[Sequence[int]],
    config: NestedModelConfig,
    trials: int,
    seed: int | None = None,
) -> ModelEvaluation:
    return evaluate_model_with_cue_transform(
        name=name,
        model=model,
        learning_set=learning_set,
        config=config,
        trials=trials,
        cue_transform=None,
        seed=seed,
    )


def evaluate_model_with_cue_transform(
    name: str,
    model: Any,
    learning_set: Sequence[Sequence[int]],
    config: NestedModelConfig,
    trials: int,
    cue_transform: Any = None,
    seed: int | None = None,
) -> ModelEvaluation:
    if trials <= 0:
        raise ValueError("trials must be positive")

    learn_start = time.perf_counter()
    graph = model.learn(learning_set)
    learning_seconds = time.perf_counter() - learn_start

    return evaluate_model_on_graph(
        name=name,
        model=model,
        graph=graph,
        learning_set=learning_set,
        config=config,
        trials=trials,
        learning_seconds=learning_seconds,
        cue_transform=cue_transform,
        seed=seed,
    )


def evaluate_model_on_graph(
    name: str,
    model: Any,
    graph: Any,
    learning_set: Sequence[Sequence[int]],
    config: NestedModelConfig,
    trials: int,
    learning_seconds: float = 0.0,
    cue_transform: Any = None,
    seed: int | None = None,
) -> ModelEvaluation:
    if trials <= 0:
        raise ValueError("trials must be positive")

    rng = random.Random(seed)
    sequence_errors = 0
    component_errors = 0
    retrieval_seconds = 0.0
    predicted_components = (config.time_steps - config.retrieval_order) * config.c2

    for _ in range(trials):
        message = learning_set[rng.randrange(len(learning_set))]
        expected = model.project_message(message)
        cue = cue_from_message(message, config)
        if cue_transform is not None:
            cue = cue_transform(cue, rng)

        retrieve_start = time.perf_counter()
        retrieved = model.retrieve(cue, graph)
        retrieval_seconds += time.perf_counter() - retrieve_start

        errors = count_component_errors(expected, retrieved, config.retrieval_order)
        if errors:
            sequence_errors += 1
            component_errors += errors

    return ModelEvaluation(
        name=name,
        num_sequences=len(learning_set),
        trials=trials,
        sequence_error_rate=sequence_errors / trials,
        component_error_rate=component_errors / (trials * predicted_components),
        graph_edges=graph.number_of_edges(),
        learning_seconds=learning_seconds,
        average_retrieval_seconds=retrieval_seconds / trials,
    )


def build_comparison_result(
    config: NestedModelConfig,
    baseline: ModelEvaluation,
    permutation: ModelEvaluation,
    seed: int | None,
) -> ComparisonResult:
    return ComparisonResult(
        config={
            "c1": config.c1,
            "c2": config.c2,
            "k": config.k,
            "sequence_length": config.sequence_length,
            "retrieval_order": config.retrieval_order,
            "time_steps": config.time_steps,
            "neurons_per_cluster": config.neurons_per_cluster,
            "seed": seed,
        },
        baseline=baseline,
        permutation=permutation,
    )


def write_comparison_result(result: ComparisonResult, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result.to_json_dict(), indent=2), encoding="utf-8")
