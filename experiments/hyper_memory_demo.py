from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nested_permutation_repo import (  # noqa: E402
    MixtureMemory,
    NestedModelConfig,
    NestedPermutationModel,
    NestedTournamentModel,
)
from nested_permutation_repo.data import cue_from_message, generate_learning_set  # noqa: E402
from nested_permutation_repo.evaluation import count_component_errors  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a small hyper-memory demo with multiple nested memories.",
    )
    parser.add_argument("--c1", type=int, default=10)
    parser.add_argument("--c2", type=int, default=4)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=80)
    parser.add_argument("--retrieval-order", type=int, default=6)
    parser.add_argument("--num-sequences", type=int, default=50)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--modules", type=int, default=4)
    parser.add_argument(
        "--split-strategy",
        type=str,
        default="round_robin",
        choices=["round_robin", "shared"],
    )
    return parser.parse_args()


def build_models(
    config: NestedModelConfig,
    modules: int,
    seed: int,
) -> list[NestedTournamentModel | NestedPermutationModel]:
    models: list[NestedTournamentModel | NestedPermutationModel] = []
    for idx in range(modules):
        rng = random.Random(seed + idx + 1)
        if idx % 2 == 0:
            models.append(NestedTournamentModel(config, rng=rng))
        else:
            models.append(NestedPermutationModel(config, rng=rng))
    return models


def main() -> None:
    args = parse_args()
    if args.modules <= 0:
        raise ValueError("modules must be positive")

    config = NestedModelConfig(
        c1=args.c1,
        c2=args.c2,
        k=args.k,
        sequence_length=args.sequence_length,
        retrieval_order=args.retrieval_order,
    )

    learning_set = generate_learning_set(
        num_sequences=args.num_sequences,
        config=config,
        seed=args.seed,
        unique_on_cue=True,
    )

    models = build_models(config, args.modules, args.seed)
    mixture = MixtureMemory(config, models=models, split_strategy=args.split_strategy)
    graphs = mixture.learn(learning_set)

    rng = random.Random(args.seed)
    sequence_errors = 0
    component_errors = 0
    predicted_components = (config.time_steps - config.retrieval_order) * config.c2

    support_sums = [0.0 for _ in range(args.modules)]
    ambiguity_sums = [0.0 for _ in range(args.modules)]

    for _ in range(args.trials):
        message = learning_set[rng.randrange(len(learning_set))]
        expected = models[0].project_message(message)
        cue = cue_from_message(message, config)

        result = mixture.retrieve_with_scores(cue, graphs)
        errors = count_component_errors(expected, result.best.retrieved, config.retrieval_order)
        if errors:
            sequence_errors += 1
            component_errors += errors

        for cand in result.candidates:
            support_sums[cand.index] += cand.support_rate
            ambiguity_sums[cand.index] += cand.average_ambiguity

    graph_edges = sum(graph.number_of_edges() for graph in graphs)
    sequence_error_rate = sequence_errors / args.trials
    component_error_rate = component_errors / (args.trials * predicted_components)

    print("hyper-memory summary")
    print(f"modules: {args.modules} ({args.split_strategy})")
    print(f"total edges: {graph_edges}")
    print(f"sequence error rate: {sequence_error_rate:.6f}")
    print(f"component error rate: {component_error_rate:.6f}")
    print("average routing scores:")
    for idx in range(args.modules):
        support = support_sums[idx] / args.trials
        ambiguity = ambiguity_sums[idx] / args.trials
        print(f"  module {idx}: support={support:.3f}, ambiguity={ambiguity:.2f}")


if __name__ == "__main__":
    main()
