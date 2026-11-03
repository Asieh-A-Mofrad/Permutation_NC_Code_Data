from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str((Path(__file__).resolve().parents[1] / ".mplconfig").resolve()),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nested_permutation_repo import (  # noqa: E402
    NestedModelConfig,
    NestedPermutationModel,
    NestedTournamentModel,
    evaluate_model_with_cue_transform,
    generate_learning_set,
    mask_cue_components,
    perturb_cue,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate nested-tournament and nested-permutation under corrupted or masked cues.",
    )
    parser.add_argument(
        "--vary",
        choices=[
            "bit_flip_rate",
            "component_zero_rate",
            "component_mask_rate",
            "component_erasure_rate",
        ],
        default="bit_flip_rate",
    )
    parser.add_argument("--values", default="0.0,0.05,0.10,0.15,0.20")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--c1", type=int, default=10)
    parser.add_argument("--c2", type=int, default=4)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=80)
    parser.add_argument("--retrieval-order", type=int, default=6)
    parser.add_argument("--num-sequences", type=int, default=20)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--bit-flip-rate", type=float, default=0.0)
    parser.add_argument(
        "--component-erasure-rate",
        type=float,
        default=0.0,
        help="Historical name: probability that a cue component is replaced by all-zero bits.",
    )
    parser.add_argument(
        "--component-zero-rate",
        type=float,
        default=0.0,
        help="Probability that a cue component is replaced by all-zero bits.",
    )
    parser.add_argument(
        "--component-mask-rate",
        type=float,
        default=0.0,
        help="Probability that a cue component is represented as unknown bits.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments" / "results" / "noisy_cue",
    )
    return parser.parse_args()


def parse_float_list(raw: str) -> list[float]:
    values = [float(value.strip()) for value in raw.split(",") if value.strip()]
    if not values:
        raise ValueError("expected at least one numeric value")
    return values


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def write_csv(rows: list[dict[str, float | int]], output_path: Path) -> None:
    if not rows:
        return
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict[str, float | int]], vary: str, output_path: Path) -> None:
    lines = [
        "# Noisy Cue Comparison Summary",
        "",
        f"Varied parameter: `{vary}`",
        "",
        "| noise level | baseline SER mean ± std | permutation SER mean ± std | baseline CER mean ± std | permutation CER mean ± std |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {value:.3f} | {bser:.6f} ± {bser_std:.6f} | {pser:.6f} ± {pser_std:.6f} | {bcer:.6f} ± {bcer_std:.6f} | {pcer:.6f} ± {pcer_std:.6f} |".format(
                value=row[vary],
                bser=row["baseline_ser_mean"],
                bser_std=row["baseline_ser_std"],
                pser=row["permutation_ser_mean"],
                pser_std=row["permutation_ser_std"],
                bcer=row["baseline_cer_mean"],
                bcer_std=row["baseline_cer_std"],
                pcer=row["permutation_cer_mean"],
                pcer_std=row["permutation_cer_std"],
            )
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_metric(rows: list[dict[str, float | int]], vary: str, metric: str, ylabel: str, output_path: Path) -> None:
    x_values = [row[vary] for row in rows]
    baseline_means = [row[f"baseline_{metric}_mean"] for row in rows]
    baseline_stds = [row[f"baseline_{metric}_std"] for row in rows]
    permutation_means = [row[f"permutation_{metric}_mean"] for row in rows]
    permutation_stds = [row[f"permutation_{metric}_std"] for row in rows]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.errorbar(x_values, baseline_means, yerr=baseline_stds, marker="o", capsize=4, label="Nested Tournament")
    ax.errorbar(x_values, permutation_means, yerr=permutation_stds, marker="s", capsize=4, label="Nested Permutation")
    ax.set_xlabel(vary.replace("_", " "))
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    values = parse_float_list(args.values)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    config = NestedModelConfig(
        c1=args.c1,
        c2=args.c2,
        k=args.k,
        sequence_length=args.sequence_length,
        retrieval_order=args.retrieval_order,
    )

    output_dir = args.output_dir / f"vary_{args.vary}"
    output_dir.mkdir(parents=True, exist_ok=True)

    aggregate_rows: list[dict[str, float | int]] = []
    per_seed_rows: list[dict[str, float | int]] = []

    for value in values:
        baseline_sers: list[float] = []
        permutation_sers: list[float] = []
        baseline_cers: list[float] = []
        permutation_cers: list[float] = []

        for seed in seeds:
            learning_set = generate_learning_set(args.num_sequences, config, seed=seed, unique_on_cue=True)

            def cue_transform(cue: list[int], rng) -> list[int]:
                bit_flip_rate = value if args.vary == "bit_flip_rate" else args.bit_flip_rate
                component_zero_rate = (
                    value
                    if args.vary in ("component_zero_rate", "component_erasure_rate")
                    else max(args.component_zero_rate, args.component_erasure_rate)
                )
                component_mask_rate = value if args.vary == "component_mask_rate" else args.component_mask_rate
                perturbed = perturb_cue(
                    cue,
                    rng,
                    bit_flip_rate=bit_flip_rate,
                    component_erasure_rate=component_zero_rate,
                    component_bits=config.k,
                )
                return mask_cue_components(
                    perturbed,
                    rng,
                    component_mask_rate=component_mask_rate,
                    component_bits=config.k,
                )

            baseline_eval = evaluate_model_with_cue_transform(
                name="nested_tournament",
                model=NestedTournamentModel(config, rng=random.Random(seed)),
                learning_set=learning_set,
                config=config,
                trials=args.trials,
                cue_transform=cue_transform,
                seed=seed,
            )
            permutation_eval = evaluate_model_with_cue_transform(
                name="nested_permutation",
                model=NestedPermutationModel(config, rng=random.Random(seed)),
                learning_set=learning_set,
                config=config,
                trials=args.trials,
                cue_transform=cue_transform,
                seed=seed,
            )

            baseline_sers.append(baseline_eval.sequence_error_rate)
            permutation_sers.append(permutation_eval.sequence_error_rate)
            baseline_cers.append(baseline_eval.component_error_rate)
            permutation_cers.append(permutation_eval.component_error_rate)
            per_seed_rows.append(
                {
                    "seed": seed,
                    args.vary: value,
                    "baseline_ser": baseline_eval.sequence_error_rate,
                    "permutation_ser": permutation_eval.sequence_error_rate,
                    "baseline_cer": baseline_eval.component_error_rate,
                    "permutation_cer": permutation_eval.component_error_rate,
                }
            )

        baseline_ser_mean, baseline_ser_std = mean_std(baseline_sers)
        permutation_ser_mean, permutation_ser_std = mean_std(permutation_sers)
        baseline_cer_mean, baseline_cer_std = mean_std(baseline_cers)
        permutation_cer_mean, permutation_cer_std = mean_std(permutation_cers)

        aggregate = {
            args.vary: value,
            "num_seeds": len(seeds),
            "baseline_ser_mean": baseline_ser_mean,
            "baseline_ser_std": baseline_ser_std,
            "permutation_ser_mean": permutation_ser_mean,
            "permutation_ser_std": permutation_ser_std,
            "baseline_cer_mean": baseline_cer_mean,
            "baseline_cer_std": baseline_cer_std,
            "permutation_cer_mean": permutation_cer_mean,
            "permutation_cer_std": permutation_cer_std,
            "delta_ser_mean": permutation_ser_mean - baseline_ser_mean,
            "delta_cer_mean": permutation_cer_mean - baseline_cer_mean,
        }
        aggregate_rows.append(aggregate)
        print(
            f"{args.vary}={value:.3f}: baseline SER={baseline_ser_mean:.6f} ± {baseline_ser_std:.6f}, "
            f"permutation SER={permutation_ser_mean:.6f} ± {permutation_ser_std:.6f}"
        )

    write_csv(per_seed_rows, output_dir / "per_seed.csv")
    write_csv(aggregate_rows, output_dir / "aggregate_summary.csv")
    write_markdown(aggregate_rows, args.vary, output_dir / "aggregate_summary.md")
    plot_metric(aggregate_rows, args.vary, "ser", "Sequence Error Rate", output_dir / "ser_noisy_cue.png")
    plot_metric(aggregate_rows, args.vary, "cer", "Component Error Rate", output_dir / "cer_noisy_cue.png")

    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "vary": args.vary,
                "values": values,
                "seeds": seeds,
                "c1": args.c1,
                "c2": args.c2,
                "k": args.k,
                "sequence_length": args.sequence_length,
                "retrieval_order": args.retrieval_order,
                "num_sequences": args.num_sequences,
                "trials": args.trials,
                "bit_flip_rate": args.bit_flip_rate,
                "component_erasure_rate": args.component_erasure_rate,
                "component_zero_rate": args.component_zero_rate,
                "component_mask_rate": args.component_mask_rate,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote noisy-cue outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
