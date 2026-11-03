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

from nested_permutation_repo import NestedModelConfig, NestedPermutationModel, NestedTournamentModel  # noqa: E402
from nested_permutation_repo.data import generate_learning_set  # noqa: E402
from nested_permutation_repo.evaluation import evaluate_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare nested-tournament and nested-permutation under fixed edge budget.",
    )
    parser.add_argument("--baseline-sequences", default="10,20,30,40")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--c1", type=int, default=10)
    parser.add_argument("--c2", type=int, default=4)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=80)
    parser.add_argument("--retrieval-order", type=int, default=6)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--search-max-sequences", type=int, default=80)
    parser.add_argument("--budget-mode", choices=["closest", "under"], default="under")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments" / "results" / "fixed_budget",
    )
    return parser.parse_args()


def parse_int_list(raw: str) -> list[int]:
    values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not values:
        raise ValueError("expected at least one integer")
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


def write_markdown(rows: list[dict[str, float | int]], output_path: Path) -> None:
    lines = [
        "# Fixed-Budget Comparison Summary",
        "",
        "| baseline sequences | matched permutation sequences | target edges | permutation edges | baseline SER mean ± std | permutation SER mean ± std | baseline CER mean ± std | permutation CER mean ± std |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {bseq} | {pseq:.2f} ± {pseq_std:.2f} | {bedges:.2f} ± {bedges_std:.2f} | {pedges:.2f} ± {pedges_std:.2f} | {bser:.6f} ± {bser_std:.6f} | {pser:.6f} ± {pser_std:.6f} | {bcer:.6f} ± {bcer_std:.6f} | {pcer:.6f} ± {pcer_std:.6f} |".format(
                bseq=row["baseline_sequences"],
                pseq=row["matched_permutation_sequences_mean"],
                pseq_std=row["matched_permutation_sequences_std"],
                bedges=row["baseline_edges_mean"],
                bedges_std=row["baseline_edges_std"],
                pedges=row["permutation_edges_mean"],
                pedges_std=row["permutation_edges_std"],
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


def find_matching_permutation_sequences(
    config: NestedModelConfig,
    target_edges: int,
    seed: int,
    search_max_sequences: int,
    budget_mode: str,
) -> tuple[int, int]:
    best_sequences = 1
    best_edges = 0
    best_delta = None
    permutation_model = NestedPermutationModel(config, rng=random.Random(seed))
    best_under_sequences = None
    best_under_edges = None
    best_under_gap = None
    for num_sequences in range(1, search_max_sequences + 1):
        learning_set = generate_learning_set(num_sequences, config, seed=seed, unique_on_cue=True)
        graph = permutation_model.learn(learning_set)
        edges = graph.number_of_edges()
        delta = abs(edges - target_edges)
        if best_delta is None or delta < best_delta:
            best_delta = delta
            best_sequences = num_sequences
            best_edges = edges
        if edges <= target_edges:
            under_gap = target_edges - edges
            if best_under_gap is None or under_gap < best_under_gap:
                best_under_gap = under_gap
                best_under_sequences = num_sequences
                best_under_edges = edges

    if budget_mode == "under" and best_under_sequences is not None and best_under_edges is not None:
        return best_under_sequences, best_under_edges
    return best_sequences, best_edges


def aggregate_seed_rows(rows: list[dict[str, float | int]]) -> dict[str, float | int]:
    baseline_ser_mean, baseline_ser_std = mean_std([row["baseline_ser"] for row in rows])
    permutation_ser_mean, permutation_ser_std = mean_std([row["permutation_ser"] for row in rows])
    baseline_cer_mean, baseline_cer_std = mean_std([row["baseline_cer"] for row in rows])
    permutation_cer_mean, permutation_cer_std = mean_std([row["permutation_cer"] for row in rows])
    baseline_edges_mean, baseline_edges_std = mean_std([row["baseline_edges"] for row in rows])
    permutation_edges_mean, permutation_edges_std = mean_std([row["permutation_edges"] for row in rows])
    matched_sequences_mean, matched_sequences_std = mean_std([row["matched_permutation_sequences"] for row in rows])
    edge_gap_mean, edge_gap_std = mean_std([row["edge_gap"] for row in rows])

    return {
        "baseline_sequences": rows[0]["baseline_sequences"],
        "num_seeds": len(rows),
        "matched_permutation_sequences_mean": matched_sequences_mean,
        "matched_permutation_sequences_std": matched_sequences_std,
        "baseline_edges_mean": baseline_edges_mean,
        "baseline_edges_std": baseline_edges_std,
        "permutation_edges_mean": permutation_edges_mean,
        "permutation_edges_std": permutation_edges_std,
        "edge_gap_mean": edge_gap_mean,
        "edge_gap_std": edge_gap_std,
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
    }


def plot_metric(rows: list[dict[str, float | int]], output_dir: Path, metric: str, ylabel: str) -> None:
    x_values = [row["baseline_sequences"] for row in rows]
    baseline_means = [row[f"baseline_{metric}_mean"] for row in rows]
    baseline_stds = [row[f"baseline_{metric}_std"] for row in rows]
    permutation_means = [row[f"permutation_{metric}_mean"] for row in rows]
    permutation_stds = [row[f"permutation_{metric}_std"] for row in rows]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.errorbar(x_values, baseline_means, yerr=baseline_stds, marker="o", capsize=4, label="Nested Tournament")
    ax.errorbar(x_values, permutation_means, yerr=permutation_stds, marker="s", capsize=4, label="Nested Permutation")
    ax.set_xlabel("baseline stored sequences")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{metric}_fixed_budget.png", dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    baseline_sequence_values = parse_int_list(args.baseline_sequences)
    seeds = parse_int_list(args.seeds)

    config = NestedModelConfig(
        c1=args.c1,
        c2=args.c2,
        k=args.k,
        sequence_length=args.sequence_length,
        retrieval_order=args.retrieval_order,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    per_seed_rows: list[dict[str, float | int]] = []
    aggregate_rows: list[dict[str, float | int]] = []

    for baseline_sequences in baseline_sequence_values:
        rows_for_value: list[dict[str, float | int]] = []
        for seed in seeds:
            baseline_learning_set = generate_learning_set(
                baseline_sequences,
                config,
                seed=seed,
                unique_on_cue=True,
            )
            baseline_eval = evaluate_model(
                name="nested_tournament",
                model=NestedTournamentModel(config, rng=random.Random(seed)),
                learning_set=baseline_learning_set,
                config=config,
                trials=args.trials,
                seed=seed,
            )

            matched_sequences, matched_edges = find_matching_permutation_sequences(
                config=config,
                target_edges=baseline_eval.graph_edges,
                seed=seed,
                search_max_sequences=args.search_max_sequences,
                budget_mode=args.budget_mode,
            )
            permutation_learning_set = generate_learning_set(
                matched_sequences,
                config,
                seed=seed,
                unique_on_cue=True,
            )
            permutation_eval = evaluate_model(
                name="nested_permutation",
                model=NestedPermutationModel(config, rng=random.Random(seed)),
                learning_set=permutation_learning_set,
                config=config,
                trials=args.trials,
                seed=seed,
            )

            row = {
                "seed": seed,
                "baseline_sequences": baseline_sequences,
                "matched_permutation_sequences": matched_sequences,
                "baseline_edges": baseline_eval.graph_edges,
                "permutation_edges": permutation_eval.graph_edges,
                "edge_gap": permutation_eval.graph_edges - baseline_eval.graph_edges,
                "baseline_ser": baseline_eval.sequence_error_rate,
                "permutation_ser": permutation_eval.sequence_error_rate,
                "baseline_cer": baseline_eval.component_error_rate,
                "permutation_cer": permutation_eval.component_error_rate,
            }
            rows_for_value.append(row)
            per_seed_rows.append(row)

        aggregate = aggregate_seed_rows(rows_for_value)
        aggregate_rows.append(aggregate)
        print(
            f"baseline_sequences={baseline_sequences}: "
            f"matched permutation load={aggregate['matched_permutation_sequences_mean']:.2f} ± {aggregate['matched_permutation_sequences_std']:.2f}, "
            f"baseline SER={aggregate['baseline_ser_mean']:.6f} ± {aggregate['baseline_ser_std']:.6f}, "
            f"permutation SER={aggregate['permutation_ser_mean']:.6f} ± {aggregate['permutation_ser_std']:.6f}"
        )

    write_csv(per_seed_rows, output_dir / "per_seed.csv")
    write_csv(aggregate_rows, output_dir / "aggregate_summary.csv")
    write_markdown(aggregate_rows, output_dir / "aggregate_summary.md")
    plot_metric(aggregate_rows, output_dir, "ser", "Sequence Error Rate")
    plot_metric(aggregate_rows, output_dir, "cer", "Component Error Rate")

    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "baseline_sequences": baseline_sequence_values,
                "seeds": seeds,
                "c1": args.c1,
                "c2": args.c2,
                "k": args.k,
                "sequence_length": args.sequence_length,
                "retrieval_order": args.retrieval_order,
                "trials": args.trials,
                "search_max_sequences": args.search_max_sequences,
                "budget_mode": args.budget_mode,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote fixed-budget outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
