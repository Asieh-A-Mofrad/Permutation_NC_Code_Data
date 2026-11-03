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
    CliqueConfig,
    CliqueMemory,
    NestedCliqueConfig,
    NestedCliqueMemory,
    StaticMixtureMemory,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare single vs modular clique/nested-clique memories under fixed edge budget.",
    )
    parser.add_argument("--memory-type", choices=["clique", "nested_clique"], default="clique")
    parser.add_argument("--baseline-patterns", default="10,20,30,40")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--c", type=int, default=12)
    parser.add_argument("--c1", type=int, default=4)
    parser.add_argument("--c2", type=int, default=3)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--erasure-rate", type=float, default=0.1)
    parser.add_argument("--cue-corruption", choices=["mask", "zero"], default="mask")
    parser.add_argument("--corruption-unit", choices=["bit", "component"], default="bit")
    parser.add_argument("--modules", type=int, default=4)
    parser.add_argument("--split-strategy", choices=["round_robin", "shared"], default="round_robin")
    parser.add_argument(
        "--routing-score",
        choices=["cue_support", "self_consistency"],
        default="cue_support",
    )
    parser.add_argument("--search-max-patterns", type=int, default=80)
    parser.add_argument("--budget-mode", choices=["closest", "under"], default="under")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments" / "results" / "fixed_budget_clique_modular",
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
        "# Fixed-Budget Modular Clique Summary",
        "",
        "| baseline patterns | matched modular patterns | target edges | modular edges | baseline SER | cue-routed SER | random SER | best-single SER | oracle SER | baseline CER | cue-routed CER | random CER | best-single CER | oracle CER |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {bseq} | {mseq:.2f} ± {mseq_std:.2f} | {bedges:.2f} ± {bedges_std:.2f} | {medges:.2f} ± {medges_std:.2f} | {bser:.6f} ± {bser_std:.6f} | {mser:.6f} ± {mser_std:.6f} | {rser:.6f} ± {rser_std:.6f} | {sser:.6f} ± {sser_std:.6f} | {oser:.6f} ± {oser_std:.6f} | {bcer:.6f} ± {bcer_std:.6f} | {mcer:.6f} ± {mcer_std:.6f} | {rcer:.6f} ± {rcer_std:.6f} | {scer:.6f} ± {scer_std:.6f} | {ocer:.6f} ± {ocer_std:.6f} |".format(
                bseq=row["baseline_patterns"],
                mseq=row["matched_modular_patterns_mean"],
                mseq_std=row["matched_modular_patterns_std"],
                bedges=row["baseline_edges_mean"],
                bedges_std=row["baseline_edges_std"],
                medges=row["modular_edges_mean"],
                medges_std=row["modular_edges_std"],
                bser=row["baseline_ser_mean"],
                bser_std=row["baseline_ser_std"],
                mser=row["modular_ser_mean"],
                mser_std=row["modular_ser_std"],
                rser=row["random_ser_mean"],
                rser_std=row["random_ser_std"],
                sser=row["best_single_ser_mean"],
                sser_std=row["best_single_ser_std"],
                oser=row["oracle_ser_mean"],
                oser_std=row["oracle_ser_std"],
                bcer=row["baseline_cer_mean"],
                bcer_std=row["baseline_cer_std"],
                mcer=row["modular_cer_mean"],
                mcer_std=row["modular_cer_std"],
                rcer=row["random_cer_mean"],
                rcer_std=row["random_cer_std"],
                scer=row["best_single_cer_mean"],
                scer_std=row["best_single_cer_std"],
                ocer=row["oracle_cer_mean"],
                ocer_std=row["oracle_cer_std"],
            )
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_config(args: argparse.Namespace):
    if args.memory_type == "clique":
        return CliqueConfig(c=args.c, k=args.k)
    return NestedCliqueConfig(c1=args.c1, c2=args.c2, k=args.k)


def build_model(memory_type: str, config):
    if memory_type == "clique":
        return CliqueMemory(config)
    return NestedCliqueMemory(config)


def build_models(memory_type: str, config, modules: int):
    return [build_model(memory_type, config) for _ in range(modules)]


def generate_learning_set(num_patterns: int, message_bits: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    patterns: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    while len(patterns) < num_patterns:
        message = [rng.randint(0, 1) for _ in range(message_bits)]
        key = tuple(message)
        if key in seen:
            continue
        seen.add(key)
        patterns.append(message)
    return patterns


def corrupt_message(
    message: list[int],
    rate: float,
    rng: random.Random,
    *,
    cue_corruption: str,
    corruption_unit: str,
    component_bits: int,
) -> list[int | None]:
    corrupted: list[int | None] = list(message)
    replacement: int | None
    if cue_corruption == "mask":
        replacement = None
    elif cue_corruption == "zero":
        replacement = 0
    else:
        raise ValueError("cue_corruption must be 'mask' or 'zero'")

    if corruption_unit == "bit":
        for index in range(len(corrupted)):
            if rng.random() < rate:
                corrupted[index] = replacement
    elif corruption_unit == "component":
        if component_bits <= 0 or len(corrupted) % component_bits != 0:
            raise ValueError("message length must be divisible by component_bits")
        for start in range(0, len(corrupted), component_bits):
            if rng.random() < rate:
                for offset in range(component_bits):
                    corrupted[start + offset] = replacement
    else:
        raise ValueError("corruption_unit must be 'bit' or 'component'")

    return corrupted


def evaluate_static_model(
    model,
    learning_set: list[list[int]],
    graph,
    trials: int,
    erasure_rate: float,
    cue_corruption: str,
    corruption_unit: str,
    seed: int,
) -> dict[str, float]:
    rng = random.Random(seed)
    sequence_errors = 0
    component_errors = 0

    expected_components = len(model.project_message(learning_set[0]))

    retrieval_seconds = 0.0
    for _ in range(trials):
        message = learning_set[rng.randrange(len(learning_set))]
        cue = corrupt_message(
            message,
            erasure_rate,
            rng,
            cue_corruption=cue_corruption,
            corruption_unit=corruption_unit,
            component_bits=model.config.k,
        )
        expected = model.project_message(message)
        start = time.perf_counter()
        retrieved = model.retrieve(cue, graph)
        retrieval_seconds += time.perf_counter() - start
        errors = sum(1 for exp, got in zip(expected, retrieved) if exp != got)
        if errors:
            sequence_errors += 1
            component_errors += errors

    return {
        "sequence_error_rate": sequence_errors / trials,
        "component_error_rate": component_errors / (trials * expected_components),
        "average_retrieval_seconds": retrieval_seconds / trials,
    }


def evaluate_modular_model(
    model,
    learning_set: list[list[int]],
    graphs,
    trials: int,
    erasure_rate: float,
    cue_corruption: str,
    corruption_unit: str,
    seed: int,
) -> dict[str, float]:
    rng = random.Random(seed)
    random_router_rng = random.Random(seed + 10_000)
    sequence_errors = 0
    component_errors = 0

    expected_components = len(model.models[0].project_message(learning_set[0]))
    retrieval_seconds = 0.0
    random_sequence_errors = 0
    random_component_errors = 0
    oracle_sequence_errors = 0
    oracle_component_errors = 0
    module_sequence_errors = [0 for _ in model.models]
    module_component_errors = [0 for _ in model.models]
    for _ in range(trials):
        message = learning_set[rng.randrange(len(learning_set))]
        cue = corrupt_message(
            message,
            erasure_rate,
            rng,
            cue_corruption=cue_corruption,
            corruption_unit=corruption_unit,
            component_bits=model.models[0].config.k,
        )
        expected = model.models[0].project_message(message)
        start = time.perf_counter()
        result = model.retrieve_with_scores(cue, graphs)
        retrieval_seconds += time.perf_counter() - start
        errors_by_module = [
            sum(1 for exp, got in zip(expected, candidate.retrieved) if exp != got)
            for candidate in result.candidates
        ]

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
        range(len(model.models)),
        key=lambda idx: (module_sequence_errors[idx], module_component_errors[idx]),
    )

    return {
        "sequence_error_rate": sequence_errors / trials,
        "component_error_rate": component_errors / (trials * expected_components),
        "random_sequence_error_rate": random_sequence_errors / trials,
        "random_component_error_rate": random_component_errors / (trials * expected_components),
        "oracle_sequence_error_rate": oracle_sequence_errors / trials,
        "oracle_component_error_rate": oracle_component_errors / (trials * expected_components),
        "best_single_sequence_error_rate": module_sequence_errors[best_single_index] / trials,
        "best_single_component_error_rate": module_component_errors[best_single_index]
        / (trials * expected_components),
        "best_single_index": best_single_index,
        "average_retrieval_seconds": retrieval_seconds / trials,
    }


def find_matching_modular_patterns(
    memory_type: str,
    config,
    target_edges: int,
    seed: int,
    search_max_patterns: int,
    budget_mode: str,
    modules: int,
    split_strategy: str,
    routing_score: str,
) -> tuple[int, int]:
    best_patterns = 1
    best_edges = 0
    best_delta = None
    best_under_patterns = None
    best_under_edges = None
    best_under_gap = None

    for num_patterns in range(1, search_max_patterns + 1):
        learning_set = generate_learning_set(num_patterns, config.message_bits, seed)
        mixture = StaticMixtureMemory(
            models=build_models(memory_type, config, modules),
            split_strategy=split_strategy,
            routing_score=routing_score,
        )
        graphs = mixture.learn(learning_set)
        edges = sum(graph.number_of_edges() for graph in graphs)
        delta = abs(edges - target_edges)
        if best_delta is None or delta < best_delta:
            best_delta = delta
            best_patterns = num_patterns
            best_edges = edges
        if edges <= target_edges:
            under_gap = target_edges - edges
            if best_under_gap is None or under_gap < best_under_gap:
                best_under_gap = under_gap
                best_under_patterns = num_patterns
                best_under_edges = edges

    if budget_mode == "under" and best_under_patterns is not None and best_under_edges is not None:
        return best_under_patterns, best_under_edges
    return best_patterns, best_edges


def aggregate_seed_rows(rows: list[dict[str, float | int]]) -> dict[str, float | int]:
    baseline_ser_mean, baseline_ser_std = mean_std([row["baseline_ser"] for row in rows])
    modular_ser_mean, modular_ser_std = mean_std([row["modular_ser"] for row in rows])
    random_ser_mean, random_ser_std = mean_std([row["random_ser"] for row in rows])
    oracle_ser_mean, oracle_ser_std = mean_std([row["oracle_ser"] for row in rows])
    best_single_ser_mean, best_single_ser_std = mean_std([row["best_single_ser"] for row in rows])
    baseline_cer_mean, baseline_cer_std = mean_std([row["baseline_cer"] for row in rows])
    modular_cer_mean, modular_cer_std = mean_std([row["modular_cer"] for row in rows])
    random_cer_mean, random_cer_std = mean_std([row["random_cer"] for row in rows])
    oracle_cer_mean, oracle_cer_std = mean_std([row["oracle_cer"] for row in rows])
    best_single_cer_mean, best_single_cer_std = mean_std([row["best_single_cer"] for row in rows])
    baseline_edges_mean, baseline_edges_std = mean_std([row["baseline_edges"] for row in rows])
    modular_edges_mean, modular_edges_std = mean_std([row["modular_edges"] for row in rows])
    matched_patterns_mean, matched_patterns_std = mean_std([row["matched_modular_patterns"] for row in rows])
    edge_gap_mean, edge_gap_std = mean_std([row["edge_gap"] for row in rows])

    return {
        "baseline_patterns": rows[0]["baseline_patterns"],
        "num_seeds": len(rows),
        "matched_modular_patterns_mean": matched_patterns_mean,
        "matched_modular_patterns_std": matched_patterns_std,
        "baseline_edges_mean": baseline_edges_mean,
        "baseline_edges_std": baseline_edges_std,
        "modular_edges_mean": modular_edges_mean,
        "modular_edges_std": modular_edges_std,
        "edge_gap_mean": edge_gap_mean,
        "edge_gap_std": edge_gap_std,
        "baseline_ser_mean": baseline_ser_mean,
        "baseline_ser_std": baseline_ser_std,
        "modular_ser_mean": modular_ser_mean,
        "modular_ser_std": modular_ser_std,
        "random_ser_mean": random_ser_mean,
        "random_ser_std": random_ser_std,
        "oracle_ser_mean": oracle_ser_mean,
        "oracle_ser_std": oracle_ser_std,
        "best_single_ser_mean": best_single_ser_mean,
        "best_single_ser_std": best_single_ser_std,
        "delta_ser_mean": modular_ser_mean - baseline_ser_mean,
        "baseline_cer_mean": baseline_cer_mean,
        "baseline_cer_std": baseline_cer_std,
        "modular_cer_mean": modular_cer_mean,
        "modular_cer_std": modular_cer_std,
        "random_cer_mean": random_cer_mean,
        "random_cer_std": random_cer_std,
        "oracle_cer_mean": oracle_cer_mean,
        "oracle_cer_std": oracle_cer_std,
        "best_single_cer_mean": best_single_cer_mean,
        "best_single_cer_std": best_single_cer_std,
        "delta_cer_mean": modular_cer_mean - baseline_cer_mean,
    }


def plot_metric(rows: list[dict[str, float | int]], output_dir: Path, metric: str, ylabel: str) -> None:
    x_values = [row["baseline_patterns"] for row in rows]
    baseline_means = [row[f"baseline_{metric}_mean"] for row in rows]
    baseline_stds = [row[f"baseline_{metric}_std"] for row in rows]
    modular_means = [row[f"modular_{metric}_mean"] for row in rows]
    modular_stds = [row[f"modular_{metric}_std"] for row in rows]
    random_means = [row[f"random_{metric}_mean"] for row in rows]
    random_stds = [row[f"random_{metric}_std"] for row in rows]
    best_single_means = [row[f"best_single_{metric}_mean"] for row in rows]
    best_single_stds = [row[f"best_single_{metric}_std"] for row in rows]
    oracle_means = [row[f"oracle_{metric}_mean"] for row in rows]
    oracle_stds = [row[f"oracle_{metric}_std"] for row in rows]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.errorbar(x_values, baseline_means, yerr=baseline_stds, marker="o", capsize=4, label="Single memory")
    ax.errorbar(x_values, modular_means, yerr=modular_stds, marker="s", capsize=4, label="Cue-routed modular")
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
    ax.set_xlabel("baseline stored patterns")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{metric}_fixed_budget_modular.png", dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    baseline_values = parse_int_list(args.baseline_patterns)
    seeds = parse_int_list(args.seeds)
    config = build_config(args)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    per_seed_rows: list[dict[str, float | int]] = []
    aggregate_rows: list[dict[str, float | int]] = []

    for baseline_patterns in baseline_values:
        rows_for_value: list[dict[str, float | int]] = []
        for seed in seeds:
            learning_set = generate_learning_set(baseline_patterns, config.message_bits, seed)
            baseline_model = build_model(args.memory_type, config)
            learn_start = time.perf_counter()
            baseline_graph = baseline_model.learn(learning_set)
            learning_seconds = time.perf_counter() - learn_start
            baseline_eval = evaluate_static_model(
                baseline_model,
                learning_set,
                baseline_graph,
                trials=args.trials,
                erasure_rate=args.erasure_rate,
                cue_corruption=args.cue_corruption,
                corruption_unit=args.corruption_unit,
                seed=seed,
            )

            matched_patterns, matched_edges = find_matching_modular_patterns(
                memory_type=args.memory_type,
                config=config,
                target_edges=baseline_graph.number_of_edges(),
                seed=seed,
                search_max_patterns=args.search_max_patterns,
                budget_mode=args.budget_mode,
                modules=args.modules,
                split_strategy=args.split_strategy,
                routing_score=args.routing_score,
            )
            modular_learning_set = generate_learning_set(matched_patterns, config.message_bits, seed)
            mixture = StaticMixtureMemory(
                models=build_models(args.memory_type, config, args.modules),
                split_strategy=args.split_strategy,
                routing_score=args.routing_score,
            )
            modular_learn_start = time.perf_counter()
            modular_graphs = mixture.learn(modular_learning_set)
            modular_learning_seconds = time.perf_counter() - modular_learn_start
            modular_eval = evaluate_modular_model(
                mixture,
                modular_learning_set,
                modular_graphs,
                trials=args.trials,
                erasure_rate=args.erasure_rate,
                cue_corruption=args.cue_corruption,
                corruption_unit=args.corruption_unit,
                seed=seed,
            )

            row = {
                "seed": seed,
                "baseline_patterns": baseline_patterns,
                "matched_modular_patterns": matched_patterns,
                "baseline_edges": baseline_graph.number_of_edges(),
                "modular_edges": sum(graph.number_of_edges() for graph in modular_graphs),
                "edge_gap": sum(graph.number_of_edges() for graph in modular_graphs)
                - baseline_graph.number_of_edges(),
                "baseline_ser": baseline_eval["sequence_error_rate"],
                "modular_ser": modular_eval["sequence_error_rate"],
                "random_ser": modular_eval["random_sequence_error_rate"],
                "oracle_ser": modular_eval["oracle_sequence_error_rate"],
                "best_single_ser": modular_eval["best_single_sequence_error_rate"],
                "baseline_cer": baseline_eval["component_error_rate"],
                "modular_cer": modular_eval["component_error_rate"],
                "random_cer": modular_eval["random_component_error_rate"],
                "oracle_cer": modular_eval["oracle_component_error_rate"],
                "best_single_cer": modular_eval["best_single_component_error_rate"],
                "best_single_index": modular_eval["best_single_index"],
                "baseline_learning_seconds": learning_seconds,
                "modular_learning_seconds": modular_learning_seconds,
                "baseline_retrieval_seconds": baseline_eval["average_retrieval_seconds"],
                "modular_retrieval_seconds": modular_eval["average_retrieval_seconds"],
            }
            rows_for_value.append(row)
            per_seed_rows.append(row)

        aggregate = aggregate_seed_rows(rows_for_value)
        aggregate_rows.append(aggregate)
        print(
            f"baseline_patterns={baseline_patterns}: "
            f"matched modular load={aggregate['matched_modular_patterns_mean']:.2f} ± {aggregate['matched_modular_patterns_std']:.2f}, "
            f"baseline SER={aggregate['baseline_ser_mean']:.6f} ± {aggregate['baseline_ser_std']:.6f}, "
            f"modular SER={aggregate['modular_ser_mean']:.6f} ± {aggregate['modular_ser_std']:.6f}"
        )

    write_csv(per_seed_rows, output_dir / "per_seed.csv")
    write_csv(aggregate_rows, output_dir / "aggregate_summary.csv")
    write_markdown(aggregate_rows, output_dir / "aggregate_summary.md")
    plot_metric(aggregate_rows, output_dir, "ser", "Sequence Error Rate")
    plot_metric(aggregate_rows, output_dir, "cer", "Component Error Rate")

    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "memory_type": args.memory_type,
                "baseline_patterns": baseline_values,
                "seeds": seeds,
                "k": args.k,
                "c": args.c,
                "c1": args.c1,
                "c2": args.c2,
                "trials": args.trials,
                "erasure_rate": args.erasure_rate,
                "cue_corruption": args.cue_corruption,
                "corruption_unit": args.corruption_unit,
                "modules": args.modules,
                "split_strategy": args.split_strategy,
                "routing_score": args.routing_score,
                "search_max_patterns": args.search_max_patterns,
                "budget_mode": args.budget_mode,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote fixed-budget modular outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
