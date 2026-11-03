from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nested_permutation_repo import (  # noqa: E402
    NestedModelConfig,
    NestedPermutationScheduleCacheModel,
    NestedPermutationScheduleExploreModel,
    NestedPermutationScheduleModel,
    evaluate_model,
    explicit_block_schedule,
    generate_learning_set,
    identity_schedule,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare decoder variants on identity and best searched schedules.",
    )
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--c1", type=int, default=10)
    parser.add_argument("--c2", type=int, default=4)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=80)
    parser.add_argument("--retrieval-order", type=int, default=6)
    parser.add_argument("--num-sequences", type=int, default=30)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--explore-steps", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments" / "results" / "schedule_decoder_comparison",
    )
    return parser.parse_args()


def parse_int_list(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def write_csv(rows: list[dict[str, float | int | str]], output_path: Path) -> None:
    if not rows:
        return
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict[str, float | int | str]], output_path: Path) -> None:
    lines = [
        "# Schedule and Decoder Comparison",
        "",
        "| model | SER mean ± std | CER mean ± std | edges | avg retrieval sec |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {name} | {ser:.6f} ± {ser_std:.6f} | {cer:.6f} ± {cer_std:.6f} | {edges:.2f} | {retrieval:.6f} |".format(
                name=row["model_name"],
                ser=row["sequence_error_rate_mean"],
                ser_std=row["sequence_error_rate_std"],
                cer=row["component_error_rate_mean"],
                cer_std=row["component_error_rate_std"],
                edges=row["graph_edges_mean"],
                retrieval=row["average_retrieval_seconds_mean"],
            )
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    seeds = parse_int_list(args.seeds)
    config = NestedModelConfig(
        c1=args.c1,
        c2=args.c2,
        k=args.k,
        sequence_length=args.sequence_length,
        retrieval_order=args.retrieval_order,
    )

    best_schedule = explicit_block_schedule(
        config.c1,
        config.c2,
        [(0, 1, 2, 3), (2, 0, 3, 1)],
        "best_multiseed_schedule",
    )
    baseline_schedule = identity_schedule(config.c1, config.c2)

    model_builders = {
        "identity_winner": lambda seed: NestedPermutationScheduleModel(
            config,
            baseline_schedule,
            rng=random.Random(seed),
        ),
        "identity_explore": lambda seed: NestedPermutationScheduleExploreModel(
            config,
            baseline_schedule,
            explore_steps=args.explore_steps,
            rng=random.Random(seed),
        ),
        "identity_cache": lambda seed: NestedPermutationScheduleCacheModel(
            config,
            baseline_schedule,
            rng=random.Random(seed),
        ),
        "best_winner": lambda seed: NestedPermutationScheduleModel(
            config,
            best_schedule,
            rng=random.Random(seed),
        ),
        "best_explore": lambda seed: NestedPermutationScheduleExploreModel(
            config,
            best_schedule,
            explore_steps=args.explore_steps,
            rng=random.Random(seed),
        ),
        "best_cache": lambda seed: NestedPermutationScheduleCacheModel(
            config,
            best_schedule,
            rng=random.Random(seed),
        ),
    }

    per_seed_rows: list[dict[str, float | int | str]] = []
    for seed in seeds:
        learning_set = generate_learning_set(
            num_sequences=args.num_sequences,
            config=config,
            seed=seed,
            unique_on_cue=True,
        )
        for model_name, builder in model_builders.items():
            evaluation = evaluate_model(
                name=model_name,
                model=builder(seed),
                learning_set=learning_set,
                config=config,
                trials=args.trials,
                seed=seed,
            )
            per_seed_rows.append(
                {
                    "seed": seed,
                    "model_name": model_name,
                    "sequence_error_rate": evaluation.sequence_error_rate,
                    "component_error_rate": evaluation.component_error_rate,
                    "graph_edges": evaluation.graph_edges,
                    "learning_seconds": evaluation.learning_seconds,
                    "average_retrieval_seconds": evaluation.average_retrieval_seconds,
                }
            )

    aggregate_rows: list[dict[str, float | int | str]] = []
    for model_name in model_builders:
        rows = [row for row in per_seed_rows if row["model_name"] == model_name]
        ser_mean, ser_std = mean_std([float(row["sequence_error_rate"]) for row in rows])
        cer_mean, cer_std = mean_std([float(row["component_error_rate"]) for row in rows])
        edges_mean, edges_std = mean_std([float(row["graph_edges"]) for row in rows])
        learn_mean, learn_std = mean_std([float(row["learning_seconds"]) for row in rows])
        retrieval_mean, retrieval_std = mean_std([float(row["average_retrieval_seconds"]) for row in rows])
        aggregate_rows.append(
            {
                "model_name": model_name,
                "num_seeds": len(rows),
                "sequence_error_rate_mean": ser_mean,
                "sequence_error_rate_std": ser_std,
                "component_error_rate_mean": cer_mean,
                "component_error_rate_std": cer_std,
                "graph_edges_mean": edges_mean,
                "graph_edges_std": edges_std,
                "learning_seconds_mean": learn_mean,
                "learning_seconds_std": learn_std,
                "average_retrieval_seconds_mean": retrieval_mean,
                "average_retrieval_seconds_std": retrieval_std,
            }
        )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(per_seed_rows, output_dir / "per_seed.csv")
    write_csv(aggregate_rows, output_dir / "aggregate_summary.csv")
    write_markdown(aggregate_rows, output_dir / "aggregate_summary.md")
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "c1": args.c1,
                "c2": args.c2,
                "k": args.k,
                "sequence_length": args.sequence_length,
                "retrieval_order": args.retrieval_order,
                "num_sequences": args.num_sequences,
                "trials": args.trials,
                "seeds": seeds,
                "explore_steps": args.explore_steps,
                "best_schedule": best_schedule.to_json_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("decoder comparison complete")


if __name__ == "__main__":
    main()
