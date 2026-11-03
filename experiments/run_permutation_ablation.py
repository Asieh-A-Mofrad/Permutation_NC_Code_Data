from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import random
import statistics
import sys
import time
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
    NestedPermutationScheduleModel,
    all_permutations,
    analyze_schedule,
    constant_shift_schedule,
    cyclic_shift_schedule,
    evaluate_model_on_graph,
    explicit_block_schedule,
    generate_learning_set,
    identity_schedule,
    sampled_second_order_diagnostics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run permutation schedule ablations for nested sequence memory.",
    )
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--c1", type=int, default=10)
    parser.add_argument("--c2", type=int, default=4)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=80)
    parser.add_argument("--retrieval-order", type=int, default=6)
    parser.add_argument("--num-sequences", type=int, default=20)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument(
        "--probe-trials",
        type=int,
        default=8,
        help="Number of stored-sequence probes for the second-order structural proxy.",
    )
    parser.add_argument(
        "--max-exhaustive-permutation-schedules",
        type=int,
        default=1000,
        help="Skip exhaustive all-permutation block schedules if the search space exceeds this size.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments" / "results" / "permutation_ablation",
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


def num_blocks(config: NestedModelConfig) -> int:
    return ((config.time_steps - 1) // config.c1) + 1


def format_permutation(permutation: tuple[int, ...]) -> str:
    return "".join(str(value) for value in permutation)


def build_candidate_schedules(
    config: NestedModelConfig,
    max_exhaustive_permutation_schedules: int,
) -> list:
    blocks = num_blocks(config)
    schedules_by_key: dict[tuple[tuple[int, ...], ...], object] = {}

    def add_schedule(schedule) -> None:
        schedules_by_key.setdefault(schedule.block_permutations, schedule)

    add_schedule(identity_schedule(config.c1, config.c2))
    add_schedule(cyclic_shift_schedule(config.c1, config.c2))

    for shift in range(config.c2):
        add_schedule(constant_shift_schedule(config.c1, config.c2, shift))

    cyclic_permutations = [
        tuple((index + shift) % config.c2 for index in range(config.c2))
        for shift in range(config.c2)
    ]
    for shifts in itertools.product(range(config.c2), repeat=blocks):
        perms = tuple(cyclic_permutations[shift] for shift in shifts)
        label = "cyclic_blocks_" + "__".join(str(shift) for shift in shifts)
        add_schedule(explicit_block_schedule(config.c1, config.c2, perms, label))

    permutations_space = all_permutations(config.c2)
    exhaustive_count = len(permutations_space) ** blocks
    if exhaustive_count <= max_exhaustive_permutation_schedules:
        for perms in itertools.product(permutations_space, repeat=blocks):
            label = "perm_blocks_" + "__".join(format_permutation(perm) for perm in perms)
            add_schedule(explicit_block_schedule(config.c1, config.c2, perms, label))

    return sorted(schedules_by_key.values(), key=lambda schedule: schedule.name)


def write_csv(rows: list[dict[str, float | int | str]], output_path: Path) -> None:
    if not rows:
        return
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict[str, float | int | str]], output_path: Path) -> None:
    lines = [
        "# Permutation Ablation Summary",
        "",
        "| rank | schedule | empirical SER mean ± std | empirical CER mean ± std | approx S-CER | approx S-SER | max channel occupancy | entropy | lag-balance | duplication | edges | sampled 2nd-order score | clique recoverable |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for index, row in enumerate(rows, start=1):
        lines.append(
            "| {rank} | {schedule} | {ser:.6f} ± {ser_std:.6f} | {cer:.6f} ± {cer_std:.6f} | {scer:.6f} | {sser:.6f} | {max_occ:.2f} | {entropy:.4f} | {lag:.4f} | {dup:.4f} | {edges:.2f} | {sampled_score:.6f} | {recoverable:.6f} |".format(
                rank=index,
                schedule=row["schedule_name"],
                ser=row["sequence_error_rate_mean"],
                ser_std=row["sequence_error_rate_std"],
                cer=row["component_error_rate_mean"],
                cer_std=row["component_error_rate_std"],
                scer=row["approximate_structural_component_error_mean"],
                sser=row["approximate_structural_sequence_error_mean"],
                max_occ=row["max_channel_occupancy_mean"],
                entropy=row["channel_entropy_mean"],
                lag=row.get("lag_balance_score_mean", 0.0),
                dup=row.get("duplication_rate_mean", 0.0),
                edges=row["graph_edges_mean"],
                sampled_score=row["sampled_second_order_score_mean"],
                recoverable=row["sampled_clique_recoverable_rate_mean"],
            )
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_ranked_ser(rows: list[dict[str, float | int | str]], output_path: Path) -> None:
    top_rows = rows[: min(15, len(rows))]
    labels = [row["schedule_name"] for row in top_rows]
    means = [row["sequence_error_rate_mean"] for row in top_rows]
    stds = [row["sequence_error_rate_std"] for row in top_rows]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(range(len(top_rows)), means, yerr=stds, capsize=4)
    ax.set_xticks(range(len(top_rows)))
    ax.set_xticklabels(labels, rotation=70, ha="right")
    ax.set_ylabel("Sequence Error Rate")
    ax.set_title("Top schedules by empirical SER")
    ax.grid(True, axis="y", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_theory_vs_empirical(rows: list[dict[str, float | int | str]], output_path: Path) -> None:
    x_values = [row["approximate_structural_component_error_mean"] for row in rows]
    y_values = [row["component_error_rate_mean"] for row in rows]

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.scatter(x_values, y_values, s=18, alpha=0.28, color="#4b5563", label="Candidate schedules")
    highlight_names = {str(rows[0]["schedule_name"]), "identity", "cyclic_shift"}
    highlight_rows = [row for row in rows if str(row["schedule_name"]) in highlight_names]
    highlight_styles = {
        str(rows[0]["schedule_name"]): ("#1f77b4", "Best SER"),
        "cyclic_shift": ("#2ca02c", "Cyclic shift"),
        "identity": ("#d62728", "Identity"),
    }
    for row in highlight_rows:
        name = str(row["schedule_name"])
        color, label = highlight_styles.get(name, ("#111827", name))
        x = row["approximate_structural_component_error_mean"]
        y = row["component_error_rate_mean"]
        ax.scatter([x], [y], s=70, color=color, edgecolor="black", linewidth=0.6, label=label, zorder=3)
    ax.set_xlabel("Approximate structural component error")
    ax.set_ylabel("Empirical component error rate")
    ax.grid(True, alpha=0.35)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_second_order_vs_empirical(rows: list[dict[str, float | int | str]], output_path: Path) -> None:
    x_values = [row["sampled_second_order_score_mean"] for row in rows]
    y_values = [row["component_error_rate_mean"] for row in rows]

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.scatter(x_values, y_values, s=18, alpha=0.28, color="#4b5563", label="Candidate schedules")
    highlight_names = {str(rows[0]["schedule_name"]), "identity", "cyclic_shift"}
    highlight_rows = [row for row in rows if str(row["schedule_name"]) in highlight_names]
    highlight_styles = {
        str(rows[0]["schedule_name"]): ("#1f77b4", "Best SER"),
        "cyclic_shift": ("#2ca02c", "Cyclic shift"),
        "identity": ("#d62728", "Identity"),
    }
    for row in highlight_rows:
        name = str(row["schedule_name"])
        color, label = highlight_styles.get(name, ("#111827", name))
        x = row["sampled_second_order_score_mean"]
        y = row["component_error_rate_mean"]
        ax.scatter([x], [y], s=70, color=color, edgecolor="black", linewidth=0.6, label=label, zorder=3)
    ax.set_xlabel("Sampled second-order ambiguity score")
    ax.set_ylabel("Empirical component error rate")
    ax.grid(True, alpha=0.35)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def aggregate_rows(rows: list[dict[str, float | int | str]]) -> list[dict[str, float | int | str]]:
    grouped: dict[str, list[dict[str, float | int | str]]] = {}
    for row in rows:
        grouped.setdefault(str(row["schedule_name"]), []).append(row)

    aggregate: list[dict[str, float | int | str]] = []
    for schedule_name, schedule_rows in grouped.items():
        ser_mean, ser_std = mean_std([float(row["sequence_error_rate"]) for row in schedule_rows])
        cer_mean, cer_std = mean_std([float(row["component_error_rate"]) for row in schedule_rows])
        edges_mean, edges_std = mean_std([float(row["graph_edges"]) for row in schedule_rows])
        learn_mean, learn_std = mean_std([float(row["learning_seconds"]) for row in schedule_rows])
        retrieve_mean, retrieve_std = mean_std([float(row["average_retrieval_seconds"]) for row in schedule_rows])
        scer_mean, scer_std = mean_std([float(row["approximate_structural_component_error"]) for row in schedule_rows])
        sser_mean, sser_std = mean_std([float(row["approximate_structural_sequence_error"]) for row in schedule_rows])
        max_occ_mean, max_occ_std = mean_std([float(row["max_channel_occupancy"]) for row in schedule_rows])
        entropy_mean, entropy_std = mean_std([float(row["channel_entropy"]) for row in schedule_rows])
        lag_mean, lag_std = mean_std([float(row["lag_balance_score"]) for row in schedule_rows])
        duplication_mean, duplication_std = mean_std([float(row["duplication_rate"]) for row in schedule_rows])
        sampled_score_mean, sampled_score_std = mean_std(
            [float(row["sampled_second_order_score"]) for row in schedule_rows]
        )
        ambiguity_mean, ambiguity_std = mean_std(
            [float(row["sampled_component_ambiguity_rate"]) for row in schedule_rows]
        )
        omission_mean, omission_std = mean_std(
            [float(row["sampled_true_candidate_omission_rate"]) for row in schedule_rows]
        )
        recoverable_mean, recoverable_std = mean_std(
            [float(row["sampled_clique_recoverable_rate"]) for row in schedule_rows]
        )

        aggregate.append(
            {
                "schedule_name": schedule_name,
                "num_seeds": len(schedule_rows),
                "sequence_error_rate_mean": ser_mean,
                "sequence_error_rate_std": ser_std,
                "component_error_rate_mean": cer_mean,
                "component_error_rate_std": cer_std,
                "graph_edges_mean": edges_mean,
                "graph_edges_std": edges_std,
                "learning_seconds_mean": learn_mean,
                "learning_seconds_std": learn_std,
                "average_retrieval_seconds_mean": retrieve_mean,
                "average_retrieval_seconds_std": retrieve_std,
                "approximate_structural_component_error_mean": scer_mean,
                "approximate_structural_component_error_std": scer_std,
                "approximate_structural_sequence_error_mean": sser_mean,
                "approximate_structural_sequence_error_std": sser_std,
                "max_channel_occupancy_mean": max_occ_mean,
                "max_channel_occupancy_std": max_occ_std,
                "channel_entropy_mean": entropy_mean,
                "channel_entropy_std": entropy_std,
                "lag_balance_score_mean": lag_mean,
                "lag_balance_score_std": lag_std,
                "duplication_rate_mean": duplication_mean,
                "duplication_rate_std": duplication_std,
                "sampled_second_order_score_mean": sampled_score_mean,
                "sampled_second_order_score_std": sampled_score_std,
                "sampled_component_ambiguity_rate_mean": ambiguity_mean,
                "sampled_component_ambiguity_rate_std": ambiguity_std,
                "sampled_true_candidate_omission_rate_mean": omission_mean,
                "sampled_true_candidate_omission_rate_std": omission_std,
                "sampled_clique_recoverable_rate_mean": recoverable_mean,
                "sampled_clique_recoverable_rate_std": recoverable_std,
            }
        )

    return sorted(
        aggregate,
        key=lambda row: (
            float(row["sequence_error_rate_mean"]),
            float(row["component_error_rate_mean"]),
            float(row["sampled_second_order_score_mean"]),
            float(row["approximate_structural_component_error_mean"]),
        ),
    )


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

    schedules = build_candidate_schedules(
        config=config,
        max_exhaustive_permutation_schedules=args.max_exhaustive_permutation_schedules,
    )
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    per_seed_rows: list[dict[str, float | int | str]] = []

    for schedule in schedules:
        for seed in seeds:
            learning_set = generate_learning_set(
                num_sequences=args.num_sequences,
                config=config,
                seed=seed,
                unique_on_cue=True,
            )
            model = NestedPermutationScheduleModel(config, schedule=schedule, rng=random.Random(seed))
            learn_start = time.perf_counter()
            graph = model.learn(learning_set)
            learning_seconds = time.perf_counter() - learn_start
            evaluation = evaluate_model_on_graph(
                name=schedule.name,
                model=model,
                graph=graph,
                learning_set=learning_set,
                config=config,
                trials=args.trials,
                learning_seconds=learning_seconds,
                seed=seed,
            )
            structural = analyze_schedule(config, schedule, args.num_sequences)
            second_order = sampled_second_order_diagnostics(
                model=model,
                graph=graph,
                learning_set=learning_set,
                probe_trials=args.probe_trials,
                seed=seed,
            )

            per_seed_rows.append(
                {
                    "seed": seed,
                    "schedule_name": schedule.name,
                    "sequence_error_rate": evaluation.sequence_error_rate,
                    "component_error_rate": evaluation.component_error_rate,
                    "graph_edges": evaluation.graph_edges,
                    "learning_seconds": evaluation.learning_seconds,
                    "average_retrieval_seconds": evaluation.average_retrieval_seconds,
                    "approximate_structural_component_error": structural.approximate_structural_component_error,
                    "approximate_structural_sequence_error": structural.approximate_structural_sequence_error,
                    "max_channel_occupancy": structural.max_channel_occupancy,
                    "channel_entropy": structural.channel_entropy,
                    "lag_balance_score": structural.lag_balance_score,
                    "duplication_rate": structural.duplication_rate,
                    "sampled_second_order_score": second_order["sampled_second_order_score"],
                    "sampled_component_ambiguity_rate": second_order["sampled_component_ambiguity_rate"],
                    "sampled_true_candidate_omission_rate": second_order["sampled_true_candidate_omission_rate"],
                    "sampled_clique_recoverable_rate": second_order["sampled_clique_recoverable_rate"],
                    "schedule_json": json.dumps(schedule.to_json_dict(), sort_keys=True),
                }
            )

    aggregate = aggregate_rows(per_seed_rows)

    write_csv(per_seed_rows, output_dir / "per_seed.csv")
    write_csv(aggregate, output_dir / "aggregate_summary.csv")
    write_markdown(aggregate, output_dir / "aggregate_summary.md")
    plot_ranked_ser(aggregate, output_dir / "ranked_ser.png")
    plot_theory_vs_empirical(aggregate, output_dir / "theory_vs_empirical_cer.png")
    plot_second_order_vs_empirical(aggregate, output_dir / "second_order_vs_empirical_cer.png")

    best_empirical = aggregate[0]
    best_theoretical = min(
        aggregate,
        key=lambda row: (
            float(row["sampled_second_order_score_mean"]),
            float(row["approximate_structural_component_error_mean"]),
            float(row["approximate_structural_sequence_error_mean"]),
        ),
    )

    (output_dir / "best_empirical.json").write_text(
        json.dumps(best_empirical, indent=2),
        encoding="utf-8",
    )
    (output_dir / "best_theoretical.json").write_text(
        json.dumps(best_theoretical, indent=2),
        encoding="utf-8",
    )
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
                "probe_trials": args.probe_trials,
                "seeds": seeds,
                "num_candidate_schedules": len(schedules),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"evaluated {len(schedules)} schedules across {len(seeds)} seeds")
    print(f"lowest-SER schedule: {best_empirical['schedule_name']}")
    print(f"best theoretical schedule: {best_theoretical['schedule_name']}")


if __name__ == "__main__":
    main()
