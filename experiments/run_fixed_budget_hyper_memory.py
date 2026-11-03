from __future__ import annotations

import argparse
import csv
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
    MixtureMemory,
    NestedModelConfig,
    NestedPermutationModel,
    NestedTournamentModel,
)
from nested_permutation_repo.data import cue_from_message, generate_learning_set  # noqa: E402
from nested_permutation_repo.evaluation import count_component_errors, evaluate_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare single-module retrieval to hyper-memory routing under fixed edge budget.",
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
    parser.add_argument("--baseline-model", choices=["tournament", "permutation"], default="tournament")
    parser.add_argument("--hyper-model", choices=["mixed", "tournament", "permutation"], default="mixed")
    parser.add_argument("--modules", type=int, default=4)
    parser.add_argument("--split-strategy", choices=["round_robin", "shared"], default="round_robin")
    parser.add_argument(
        "--routing-score",
        choices=["cue_support", "self_consistency"],
        default="cue_support",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments" / "results" / "fixed_budget_hyper",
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
        "# Fixed-Budget Hyper-Memory Summary",
        "",
        "| baseline sequences | matched hyper sequences | target edges | hyper edges | baseline SER | cue-routed SER | random SER | best-single SER | oracle SER | baseline CER | cue-routed CER | random CER | best-single CER | oracle CER |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {bseq} | {hseq:.2f} ± {hseq_std:.2f} | {bedges:.2f} ± {bedges_std:.2f} | {hedges:.2f} ± {hedges_std:.2f} | {bser:.6f} ± {bser_std:.6f} | {hser:.6f} ± {hser_std:.6f} | {rser:.6f} ± {rser_std:.6f} | {sser:.6f} ± {sser_std:.6f} | {oser:.6f} ± {oser_std:.6f} | {bcer:.6f} ± {bcer_std:.6f} | {hcer:.6f} ± {hcer_std:.6f} | {rcer:.6f} ± {rcer_std:.6f} | {scer:.6f} ± {scer_std:.6f} | {ocer:.6f} ± {ocer_std:.6f} |".format(
                bseq=row["baseline_sequences"],
                hseq=row["matched_hyper_sequences_mean"],
                hseq_std=row["matched_hyper_sequences_std"],
                bedges=row["baseline_edges_mean"],
                bedges_std=row["baseline_edges_std"],
                hedges=row["hyper_edges_mean"],
                hedges_std=row["hyper_edges_std"],
                bser=row["baseline_ser_mean"],
                bser_std=row["baseline_ser_std"],
                hser=row["hyper_ser_mean"],
                hser_std=row["hyper_ser_std"],
                rser=row["random_ser_mean"],
                rser_std=row["random_ser_std"],
                sser=row["best_single_ser_mean"],
                sser_std=row["best_single_ser_std"],
                oser=row["oracle_ser_mean"],
                oser_std=row["oracle_ser_std"],
                bcer=row["baseline_cer_mean"],
                bcer_std=row["baseline_cer_std"],
                hcer=row["hyper_cer_mean"],
                hcer_std=row["hyper_cer_std"],
                rcer=row["random_cer_mean"],
                rcer_std=row["random_cer_std"],
                scer=row["best_single_cer_mean"],
                scer_std=row["best_single_cer_std"],
                ocer=row["oracle_cer_mean"],
                ocer_std=row["oracle_cer_std"],
            )
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_baseline_model(config: NestedModelConfig, baseline_model: str, seed: int):
    if baseline_model == "permutation":
        return NestedPermutationModel(config, rng=random.Random(seed))
    return NestedTournamentModel(config, rng=random.Random(seed))


def build_hyper_models(config: NestedModelConfig, hyper_model: str, modules: int, seed: int):
    models = []
    for idx in range(modules):
        rng_seed = seed + 100 + idx
        if hyper_model == "tournament":
            models.append(NestedTournamentModel(config, rng=random.Random(rng_seed)))
        elif hyper_model == "permutation":
            models.append(NestedPermutationModel(config, rng=random.Random(rng_seed)))
        else:
            if idx % 2 == 0:
                models.append(NestedTournamentModel(config, rng=random.Random(rng_seed)))
            else:
                models.append(NestedPermutationModel(config, rng=random.Random(rng_seed)))
    return models


def evaluate_hyper_memory(
    config: NestedModelConfig,
    learning_set,
    models,
    split_strategy: str,
    routing_score: str,
    trials: int,
    seed: int,
):
    mixture = MixtureMemory(
        config,
        models=models,
        split_strategy=split_strategy,
        routing_score=routing_score,
    )
    learn_start = time.perf_counter()
    graphs = mixture.learn(learning_set)
    learning_seconds = time.perf_counter() - learn_start
    total_edges = sum(graph.number_of_edges() for graph in graphs)

    rng = random.Random(seed)
    random_router_rng = random.Random(seed + 10_000)
    sequence_errors = 0
    component_errors = 0
    retrieval_seconds = 0.0
    predicted_components = (config.time_steps - config.retrieval_order) * config.c2
    random_sequence_errors = 0
    random_component_errors = 0
    oracle_sequence_errors = 0
    oracle_component_errors = 0
    module_sequence_errors = [0 for _ in models]
    module_component_errors = [0 for _ in models]

    for _ in range(trials):
        message = learning_set[rng.randrange(len(learning_set))]
        expected = models[0].project_message(message)
        cue = cue_from_message(message, config)

        retrieve_start = time.perf_counter()
        result = mixture.retrieve_with_scores(cue, graphs)
        retrieval_seconds += time.perf_counter() - retrieve_start

        errors_by_module = [
            count_component_errors(expected, candidate.retrieved, config.retrieval_order)
            for candidate in result.candidates
        ]

        retrieved = result.best.retrieved
        errors = errors_by_module[result.best.index]
        if errors:
            sequence_errors += 1
            component_errors += errors

        random_index = random_router_rng.randrange(len(result.candidates))
        random_errors = errors_by_module[random_index]
        if random_errors:
            random_sequence_errors += 1
            random_component_errors += random_errors

        oracle_index = min(
            range(len(result.candidates)),
            key=lambda idx: (
                errors_by_module[idx],
                result.candidates[idx].average_ambiguity,
                -result.candidates[idx].support_rate,
            ),
        )
        oracle_errors = errors_by_module[oracle_index]
        if oracle_errors:
            oracle_sequence_errors += 1
            oracle_component_errors += oracle_errors

        for idx, module_errors in enumerate(errors_by_module):
            if module_errors:
                module_sequence_errors[idx] += 1
                module_component_errors[idx] += module_errors

    best_single_index = min(
        range(len(models)),
        key=lambda idx: (module_sequence_errors[idx], module_component_errors[idx]),
    )

    return {
        "sequence_error_rate": sequence_errors / trials,
        "component_error_rate": component_errors / (trials * predicted_components),
        "random_sequence_error_rate": random_sequence_errors / trials,
        "random_component_error_rate": random_component_errors / (trials * predicted_components),
        "oracle_sequence_error_rate": oracle_sequence_errors / trials,
        "oracle_component_error_rate": oracle_component_errors / (trials * predicted_components),
        "best_single_sequence_error_rate": module_sequence_errors[best_single_index] / trials,
        "best_single_component_error_rate": module_component_errors[best_single_index]
        / (trials * predicted_components),
        "best_single_index": best_single_index,
        "graph_edges": total_edges,
        "learning_seconds": learning_seconds,
        "average_retrieval_seconds": retrieval_seconds / trials,
    }


def find_matching_hyper_sequences(
    config: NestedModelConfig,
    target_edges: int,
    seed: int,
    search_max_sequences: int,
    budget_mode: str,
    hyper_model: str,
    modules: int,
    split_strategy: str,
    routing_score: str,
) -> tuple[int, int]:
    best_sequences = 1
    best_edges = 0
    best_delta = None
    best_under_sequences = None
    best_under_edges = None
    best_under_gap = None

    for num_sequences in range(1, search_max_sequences + 1):
        learning_set = generate_learning_set(num_sequences, config, seed=seed, unique_on_cue=True)
        models = build_hyper_models(config, hyper_model, modules, seed)
        mixture = MixtureMemory(
            config,
            models=models,
            split_strategy=split_strategy,
            routing_score=routing_score,
        )
        graphs = mixture.learn(learning_set)
        edges = sum(graph.number_of_edges() for graph in graphs)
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
    hyper_ser_mean, hyper_ser_std = mean_std([row["hyper_ser"] for row in rows])
    random_ser_mean, random_ser_std = mean_std([row["random_ser"] for row in rows])
    oracle_ser_mean, oracle_ser_std = mean_std([row["oracle_ser"] for row in rows])
    best_single_ser_mean, best_single_ser_std = mean_std([row["best_single_ser"] for row in rows])
    baseline_cer_mean, baseline_cer_std = mean_std([row["baseline_cer"] for row in rows])
    hyper_cer_mean, hyper_cer_std = mean_std([row["hyper_cer"] for row in rows])
    random_cer_mean, random_cer_std = mean_std([row["random_cer"] for row in rows])
    oracle_cer_mean, oracle_cer_std = mean_std([row["oracle_cer"] for row in rows])
    best_single_cer_mean, best_single_cer_std = mean_std([row["best_single_cer"] for row in rows])
    baseline_edges_mean, baseline_edges_std = mean_std([row["baseline_edges"] for row in rows])
    hyper_edges_mean, hyper_edges_std = mean_std([row["hyper_edges"] for row in rows])
    matched_sequences_mean, matched_sequences_std = mean_std([row["matched_hyper_sequences"] for row in rows])
    edge_gap_mean, edge_gap_std = mean_std([row["edge_gap"] for row in rows])

    return {
        "baseline_sequences": rows[0]["baseline_sequences"],
        "num_seeds": len(rows),
        "matched_hyper_sequences_mean": matched_sequences_mean,
        "matched_hyper_sequences_std": matched_sequences_std,
        "baseline_edges_mean": baseline_edges_mean,
        "baseline_edges_std": baseline_edges_std,
        "hyper_edges_mean": hyper_edges_mean,
        "hyper_edges_std": hyper_edges_std,
        "edge_gap_mean": edge_gap_mean,
        "edge_gap_std": edge_gap_std,
        "baseline_ser_mean": baseline_ser_mean,
        "baseline_ser_std": baseline_ser_std,
        "hyper_ser_mean": hyper_ser_mean,
        "hyper_ser_std": hyper_ser_std,
        "random_ser_mean": random_ser_mean,
        "random_ser_std": random_ser_std,
        "oracle_ser_mean": oracle_ser_mean,
        "oracle_ser_std": oracle_ser_std,
        "best_single_ser_mean": best_single_ser_mean,
        "best_single_ser_std": best_single_ser_std,
        "delta_ser_mean": hyper_ser_mean - baseline_ser_mean,
        "baseline_cer_mean": baseline_cer_mean,
        "baseline_cer_std": baseline_cer_std,
        "hyper_cer_mean": hyper_cer_mean,
        "hyper_cer_std": hyper_cer_std,
        "random_cer_mean": random_cer_mean,
        "random_cer_std": random_cer_std,
        "oracle_cer_mean": oracle_cer_mean,
        "oracle_cer_std": oracle_cer_std,
        "best_single_cer_mean": best_single_cer_mean,
        "best_single_cer_std": best_single_cer_std,
        "delta_cer_mean": hyper_cer_mean - baseline_cer_mean,
    }


def plot_metric(rows: list[dict[str, float | int]], output_dir: Path, metric: str, ylabel: str) -> None:
    x_values = [row["baseline_sequences"] for row in rows]
    baseline_means = [row[f"baseline_{metric}_mean"] for row in rows]
    baseline_stds = [row[f"baseline_{metric}_std"] for row in rows]
    hyper_means = [row[f"hyper_{metric}_mean"] for row in rows]
    hyper_stds = [row[f"hyper_{metric}_std"] for row in rows]
    random_means = [row[f"random_{metric}_mean"] for row in rows]
    random_stds = [row[f"random_{metric}_std"] for row in rows]
    best_single_means = [row[f"best_single_{metric}_mean"] for row in rows]
    best_single_stds = [row[f"best_single_{metric}_std"] for row in rows]
    oracle_means = [row[f"oracle_{metric}_mean"] for row in rows]
    oracle_stds = [row[f"oracle_{metric}_std"] for row in rows]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.errorbar(x_values, baseline_means, yerr=baseline_stds, marker="o", capsize=4, label="Single model")
    ax.errorbar(x_values, hyper_means, yerr=hyper_stds, marker="s", capsize=4, label="Cue-routed hyper")
    ax.errorbar(x_values, random_means, yerr=random_stds, marker="^", capsize=4, label="Random module")
    ax.errorbar(
        x_values,
        best_single_means,
        yerr=best_single_stds,
        marker="D",
        capsize=4,
        label="Best single module",
    )
    ax.errorbar(x_values, oracle_means, yerr=oracle_stds, marker="x", capsize=4, label="Oracle module")
    ax.set_xlabel("baseline stored sequences")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{metric}_fixed_budget_hyper.png", dpi=300)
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
                name=f"baseline_{args.baseline_model}",
                model=build_baseline_model(config, args.baseline_model, seed),
                learning_set=baseline_learning_set,
                config=config,
                trials=args.trials,
                seed=seed,
            )

            matched_sequences, matched_edges = find_matching_hyper_sequences(
                config=config,
                target_edges=baseline_eval.graph_edges,
                seed=seed,
                search_max_sequences=args.search_max_sequences,
                budget_mode=args.budget_mode,
                hyper_model=args.hyper_model,
                modules=args.modules,
                split_strategy=args.split_strategy,
                routing_score=args.routing_score,
            )
            hyper_learning_set = generate_learning_set(
                matched_sequences,
                config,
                seed=seed,
                unique_on_cue=True,
            )
            hyper_models = build_hyper_models(config, args.hyper_model, args.modules, seed)
            hyper_eval = evaluate_hyper_memory(
                config=config,
                learning_set=hyper_learning_set,
                    models=hyper_models,
                    split_strategy=args.split_strategy,
                    routing_score=args.routing_score,
                    trials=args.trials,
                    seed=seed,
                )

            row = {
                "seed": seed,
                "baseline_sequences": baseline_sequences,
                "matched_hyper_sequences": matched_sequences,
                "baseline_edges": baseline_eval.graph_edges,
                "hyper_edges": hyper_eval["graph_edges"],
                "edge_gap": hyper_eval["graph_edges"] - baseline_eval.graph_edges,
                "baseline_ser": baseline_eval.sequence_error_rate,
                "hyper_ser": hyper_eval["sequence_error_rate"],
                "random_ser": hyper_eval["random_sequence_error_rate"],
                "oracle_ser": hyper_eval["oracle_sequence_error_rate"],
                "best_single_ser": hyper_eval["best_single_sequence_error_rate"],
                "baseline_cer": baseline_eval.component_error_rate,
                "hyper_cer": hyper_eval["component_error_rate"],
                "random_cer": hyper_eval["random_component_error_rate"],
                "oracle_cer": hyper_eval["oracle_component_error_rate"],
                "best_single_cer": hyper_eval["best_single_component_error_rate"],
                "best_single_index": hyper_eval["best_single_index"],
            }
            rows_for_value.append(row)
            per_seed_rows.append(row)

        aggregate = aggregate_seed_rows(rows_for_value)
        aggregate_rows.append(aggregate)
        print(
            f"baseline_sequences={baseline_sequences}: "
            f"matched hyper load={aggregate['matched_hyper_sequences_mean']:.2f} ± {aggregate['matched_hyper_sequences_std']:.2f}, "
            f"baseline SER={aggregate['baseline_ser_mean']:.6f} ± {aggregate['baseline_ser_std']:.6f}, "
            f"hyper SER={aggregate['hyper_ser_mean']:.6f} ± {aggregate['hyper_ser_std']:.6f}"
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
                "baseline_model": args.baseline_model,
                "hyper_model": args.hyper_model,
                "modules": args.modules,
                "split_strategy": args.split_strategy,
                "routing_score": args.routing_score,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote fixed-budget hyper-memory outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
