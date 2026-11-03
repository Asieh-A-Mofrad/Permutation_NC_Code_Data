from __future__ import annotations

import argparse
import csv
import json
import os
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

from nested_permutation_repo import NestedModelConfig, run_comparison  # noqa: E402


ALLOWED_VARY = {
    "num_sequences",
    "retrieval_order",
    "sequence_length",
    "c1",
    "c2",
    "k",
}

METRICS = [
    ("baseline_ser_mean", "baseline_ser_std", "permutation_ser_mean", "permutation_ser_std", "sequence_error_rate", "Sequence Error Rate"),
    ("baseline_cer_mean", "baseline_cer_std", "permutation_cer_mean", "permutation_cer_std", "component_error_rate", "Component Error Rate"),
    ("baseline_edges_mean", "baseline_edges_std", "permutation_edges_mean", "permutation_edges_std", "graph_edges", "Graph Edges"),
    ("baseline_learning_seconds_mean", "baseline_learning_seconds_std", "permutation_learning_seconds_mean", "permutation_learning_seconds_std", "learning_seconds", "Learning Time (s)"),
    ("baseline_retrieval_seconds_mean", "baseline_retrieval_seconds_std", "permutation_retrieval_seconds_mean", "permutation_retrieval_seconds_std", "average_retrieval_seconds", "Average Retrieval Time (s)"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a multi-seed batch comparison with mean/std tables and plots.",
    )
    parser.add_argument("--vary", choices=sorted(ALLOWED_VARY), default="num_sequences")
    parser.add_argument("--values", default="10,20,30,40,50")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--c1", type=int, default=10)
    parser.add_argument("--c2", type=int, default=4)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=80)
    parser.add_argument("--retrieval-order", type=int, default=6)
    parser.add_argument("--num-sequences", type=int, default=50)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments" / "results" / "multiseed",
    )
    return parser.parse_args()


def parse_int_list(raw: str) -> list[int]:
    values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not values:
        raise ValueError("expected at least one integer")
    return values


def build_config(args: argparse.Namespace, vary: str, value: int) -> tuple[NestedModelConfig, int]:
    c1 = value if vary == "c1" else args.c1
    c2 = value if vary == "c2" else args.c2
    k = value if vary == "k" else args.k
    sequence_length = value if vary == "sequence_length" else args.sequence_length
    retrieval_order = value if vary == "retrieval_order" else args.retrieval_order
    num_sequences = value if vary == "num_sequences" else args.num_sequences
    config = NestedModelConfig(
        c1=c1,
        c2=c2,
        k=k,
        sequence_length=sequence_length,
        retrieval_order=retrieval_order,
    )
    return config, num_sequences


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def aggregate_rows(vary: str, value: int, per_seed_results: list[dict[str, float | int]], num_sequences: int, trials: int) -> dict[str, float | int]:
    baseline_ser_mean, baseline_ser_std = mean_std([row["baseline_ser"] for row in per_seed_results])
    permutation_ser_mean, permutation_ser_std = mean_std([row["permutation_ser"] for row in per_seed_results])
    baseline_cer_mean, baseline_cer_std = mean_std([row["baseline_cer"] for row in per_seed_results])
    permutation_cer_mean, permutation_cer_std = mean_std([row["permutation_cer"] for row in per_seed_results])
    baseline_edges_mean, baseline_edges_std = mean_std([row["baseline_edges"] for row in per_seed_results])
    permutation_edges_mean, permutation_edges_std = mean_std([row["permutation_edges"] for row in per_seed_results])
    baseline_learning_seconds_mean, baseline_learning_seconds_std = mean_std([row["baseline_learning_seconds"] for row in per_seed_results])
    permutation_learning_seconds_mean, permutation_learning_seconds_std = mean_std([row["permutation_learning_seconds"] for row in per_seed_results])
    baseline_retrieval_seconds_mean, baseline_retrieval_seconds_std = mean_std([row["baseline_retrieval_seconds"] for row in per_seed_results])
    permutation_retrieval_seconds_mean, permutation_retrieval_seconds_std = mean_std([row["permutation_retrieval_seconds"] for row in per_seed_results])

    return {
        vary: value,
        "num_sequences": num_sequences,
        "trials": trials,
        "num_seeds": len(per_seed_results),
        "baseline_ser_mean": baseline_ser_mean,
        "baseline_ser_std": baseline_ser_std,
        "permutation_ser_mean": permutation_ser_mean,
        "permutation_ser_std": permutation_ser_std,
        "delta_ser_mean": permutation_ser_mean - baseline_ser_mean,
        "baseline_cer_mean": baseline_cer_mean,
        "baseline_cer_std": baseline_cer_std,
        "permutation_cer_mean": permutation_cer_mean,
        "permutation_cer_std": permutation_cer_std,
        "delta_cer_mean": permutation_cer_mean - baseline_cer_mean,
        "baseline_edges_mean": baseline_edges_mean,
        "baseline_edges_std": baseline_edges_std,
        "permutation_edges_mean": permutation_edges_mean,
        "permutation_edges_std": permutation_edges_std,
        "delta_edges_mean": permutation_edges_mean - baseline_edges_mean,
        "baseline_learning_seconds_mean": baseline_learning_seconds_mean,
        "baseline_learning_seconds_std": baseline_learning_seconds_std,
        "permutation_learning_seconds_mean": permutation_learning_seconds_mean,
        "permutation_learning_seconds_std": permutation_learning_seconds_std,
        "baseline_retrieval_seconds_mean": baseline_retrieval_seconds_mean,
        "baseline_retrieval_seconds_std": baseline_retrieval_seconds_std,
        "permutation_retrieval_seconds_mean": permutation_retrieval_seconds_mean,
        "permutation_retrieval_seconds_std": permutation_retrieval_seconds_std,
    }


def single_seed_row(seed: int, result: object, vary: str, value: int) -> dict[str, float | int]:
    return {
        "seed": seed,
        vary: value,
        "baseline_ser": result.baseline.sequence_error_rate,
        "permutation_ser": result.permutation.sequence_error_rate,
        "baseline_cer": result.baseline.component_error_rate,
        "permutation_cer": result.permutation.component_error_rate,
        "baseline_edges": result.baseline.graph_edges,
        "permutation_edges": result.permutation.graph_edges,
        "baseline_learning_seconds": result.baseline.learning_seconds,
        "permutation_learning_seconds": result.permutation.learning_seconds,
        "baseline_retrieval_seconds": result.baseline.average_retrieval_seconds,
        "permutation_retrieval_seconds": result.permutation.average_retrieval_seconds,
    }


def write_csv(rows: list[dict[str, float | int]], output_path: Path) -> None:
    if not rows:
        return
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict[str, float | int]], vary: str, seeds: list[int], output_path: Path) -> None:
    lines = [
        "# Multi-Seed Batch Comparison Summary",
        "",
        f"Varied parameter: `{vary}`",
        f"Seeds: `{', '.join(str(seed) for seed in seeds)}`",
        "",
        "| value | baseline SER mean ± std | permutation SER mean ± std | delta SER mean | baseline CER mean ± std | permutation CER mean ± std | delta CER mean |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {value} | {bser:.6f} ± {bser_std:.6f} | {pser:.6f} ± {pser_std:.6f} | {dser:.6f} | {bcer:.6f} ± {bcer_std:.6f} | {pcer:.6f} ± {pcer_std:.6f} | {dcer:.6f} |".format(
                value=row[vary],
                bser=row["baseline_ser_mean"],
                bser_std=row["baseline_ser_std"],
                pser=row["permutation_ser_mean"],
                pser_std=row["permutation_ser_std"],
                dser=row["delta_ser_mean"],
                bcer=row["baseline_cer_mean"],
                bcer_std=row["baseline_cer_std"],
                pcer=row["permutation_cer_mean"],
                pcer_std=row["permutation_cer_std"],
                dcer=row["delta_cer_mean"],
            )
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_metric_with_error(
    rows: list[dict[str, float | int]],
    vary: str,
    baseline_mean_key: str,
    baseline_std_key: str,
    permutation_mean_key: str,
    permutation_std_key: str,
    ylabel: str,
    output_path: Path,
) -> None:
    x_values = [row[vary] for row in rows]
    baseline_means = [row[baseline_mean_key] for row in rows]
    baseline_stds = [row[baseline_std_key] for row in rows]
    permutation_means = [row[permutation_mean_key] for row in rows]
    permutation_stds = [row[permutation_std_key] for row in rows]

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


def plot_combined(rows: list[dict[str, float | int]], vary: str, output_path: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 12))
    axes_flat = axes.flatten()
    for index, (b_mean, b_std, p_mean, p_std, _, ylabel) in enumerate(METRICS):
        ax = axes_flat[index]
        x_values = [row[vary] for row in rows]
        ax.errorbar(x_values, [row[b_mean] for row in rows], yerr=[row[b_std] for row in rows], marker="o", capsize=4, label="Nested Tournament")
        ax.errorbar(x_values, [row[p_mean] for row in rows], yerr=[row[p_std] for row in rows], marker="s", capsize=4, label="Nested Permutation")
        ax.set_xlabel(vary.replace("_", " "))
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.35)
    axes_flat[0].legend()
    axes_flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    values = parse_int_list(args.values)
    seeds = parse_int_list(args.seeds)
    output_dir = args.output_dir / f"vary_{args.vary}"
    output_dir.mkdir(parents=True, exist_ok=True)

    aggregate_rows_list: list[dict[str, float | int]] = []
    seed_rows: list[dict[str, float | int]] = []

    for value in values:
        config, num_sequences = build_config(args, args.vary, value)
        per_seed_rows: list[dict[str, float | int]] = []
        per_seed_results: list[dict[str, float | int]] = []
        for seed in seeds:
            result = run_comparison(
                config=config,
                num_sequences=num_sequences,
                trials=args.trials,
                seed=seed,
            )
            row = single_seed_row(seed, result, args.vary, value)
            per_seed_rows.append(row)
            per_seed_results.append(row)
            seed_rows.append(row)

        aggregate = aggregate_rows(
            vary=args.vary,
            value=value,
            per_seed_results=per_seed_results,
            num_sequences=num_sequences,
            trials=args.trials,
        )
        aggregate_rows_list.append(aggregate)

        single_output = output_dir / f"{args.vary}_{value}_multiseed.json"
        single_output.write_text(
            json.dumps(
                {
                    "vary": args.vary,
                    "value": value,
                    "seeds": seeds,
                    "config": {
                        "c1": config.c1,
                        "c2": config.c2,
                        "k": config.k,
                        "sequence_length": config.sequence_length,
                        "retrieval_order": config.retrieval_order,
                        "num_sequences": num_sequences,
                        "trials": args.trials,
                    },
                    "per_seed": per_seed_rows,
                    "aggregate": aggregate,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"{args.vary}={value}: baseline SER={aggregate['baseline_ser_mean']:.6f} ± {aggregate['baseline_ser_std']:.6f}, "
            f"permutation SER={aggregate['permutation_ser_mean']:.6f} ± {aggregate['permutation_ser_std']:.6f}"
        )

    write_csv(seed_rows, output_dir / "per_seed.csv")
    write_csv(aggregate_rows_list, output_dir / "aggregate_summary.csv")
    write_markdown(aggregate_rows_list, args.vary, seeds, output_dir / "aggregate_summary.md")

    for b_mean, b_std, p_mean, p_std, filename_stem, ylabel in METRICS:
        plot_metric_with_error(
            rows=aggregate_rows_list,
            vary=args.vary,
            baseline_mean_key=b_mean,
            baseline_std_key=b_std,
            permutation_mean_key=p_mean,
            permutation_std_key=p_std,
            ylabel=ylabel,
            output_path=output_dir / f"{filename_stem}_errorbars.png",
        )

    plot_combined(aggregate_rows_list, args.vary, output_dir / "combined_metrics_errorbars.png")
    print(f"wrote multi-seed outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
