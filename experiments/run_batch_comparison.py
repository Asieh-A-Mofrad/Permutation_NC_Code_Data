from __future__ import annotations

import argparse
import csv
import json
import os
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
    ("baseline_ser", "permutation_ser", "sequence_error_rate", "Sequence Error Rate"),
    ("baseline_cer", "permutation_cer", "component_error_rate", "Component Error Rate"),
    ("baseline_edges", "permutation_edges", "graph_edges", "Graph Edges"),
    ("baseline_learning_seconds", "permutation_learning_seconds", "learning_seconds", "Learning Time (s)"),
    ("baseline_retrieval_seconds", "permutation_retrieval_seconds", "average_retrieval_seconds", "Average Retrieval Time (s)"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a batch comparison and generate tables and plots.",
    )
    parser.add_argument("--vary", choices=sorted(ALLOWED_VARY), default="num_sequences")
    parser.add_argument("--values", default="10,20,30,40,50")
    parser.add_argument("--c1", type=int, default=10)
    parser.add_argument("--c2", type=int, default=4)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=80)
    parser.add_argument("--retrieval-order", type=int, default=6)
    parser.add_argument("--num-sequences", type=int, default=50)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments" / "results" / "batch",
    )
    return parser.parse_args()


def parse_values(raw: str) -> list[int]:
    values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not values:
        raise ValueError("values must contain at least one integer")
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


def result_row(vary: str, value: int, result: object) -> dict[str, float | int]:
    return {
        vary: value,
        "num_sequences": result.baseline.num_sequences,
        "trials": result.baseline.trials,
        "baseline_ser": result.baseline.sequence_error_rate,
        "permutation_ser": result.permutation.sequence_error_rate,
        "delta_ser": result.permutation.sequence_error_rate - result.baseline.sequence_error_rate,
        "baseline_cer": result.baseline.component_error_rate,
        "permutation_cer": result.permutation.component_error_rate,
        "delta_cer": result.permutation.component_error_rate - result.baseline.component_error_rate,
        "baseline_edges": result.baseline.graph_edges,
        "permutation_edges": result.permutation.graph_edges,
        "delta_edges": result.permutation.graph_edges - result.baseline.graph_edges,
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


def write_markdown(rows: list[dict[str, float | int]], vary: str, output_path: Path) -> None:
    lines = [
        "# Batch Comparison Summary",
        "",
        f"Varied parameter: `{vary}`",
        "",
        "| value | baseline SER | permutation SER | delta SER | baseline CER | permutation CER | delta CER | baseline edges | permutation edges |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {value} | {bser:.6f} | {pser:.6f} | {dser:.6f} | {bcer:.6f} | {pcer:.6f} | {dcer:.6f} | {bedges} | {pedges} |".format(
                value=row[vary],
                bser=row["baseline_ser"],
                pser=row["permutation_ser"],
                dser=row["delta_ser"],
                bcer=row["baseline_cer"],
                pcer=row["permutation_cer"],
                dcer=row["delta_cer"],
                bedges=row["baseline_edges"],
                pedges=row["permutation_edges"],
            )
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_metric(
    rows: list[dict[str, float | int]],
    vary: str,
    baseline_key: str,
    permutation_key: str,
    ylabel: str,
    output_path: Path,
) -> None:
    x_values = [row[vary] for row in rows]
    baseline_values = [row[baseline_key] for row in rows]
    permutation_values = [row[permutation_key] for row in rows]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x_values, baseline_values, marker="o", label="Nested Tournament")
    ax.plot(x_values, permutation_values, marker="s", label="Nested Permutation")
    ax.set_xlabel(vary.replace("_", " "))
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_combined(rows: list[dict[str, float | int]], vary: str, output_path: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(11, 12))
    axes_flat = axes.flatten()

    metric_pairs = [
        ("baseline_ser", "permutation_ser", "Sequence Error Rate"),
        ("baseline_cer", "permutation_cer", "Component Error Rate"),
        ("baseline_edges", "permutation_edges", "Graph Edges"),
        ("baseline_learning_seconds", "permutation_learning_seconds", "Learning Time (s)"),
        ("baseline_retrieval_seconds", "permutation_retrieval_seconds", "Avg Retrieval Time (s)"),
    ]

    x_values = [row[vary] for row in rows]
    for index, (baseline_key, permutation_key, ylabel) in enumerate(metric_pairs):
        ax = axes_flat[index]
        ax.plot(x_values, [row[baseline_key] for row in rows], marker="o", label="Nested Tournament")
        ax.plot(x_values, [row[permutation_key] for row in rows], marker="s", label="Nested Permutation")
        ax.set_xlabel(vary.replace("_", " "))
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.35)

    axes_flat[0].legend()
    axes_flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    values = parse_values(args.values)
    output_dir = args.output_dir / f"vary_{args.vary}"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | int]] = []
    for value in values:
        config, num_sequences = build_config(args, args.vary, value)
        result = run_comparison(
            config=config,
            num_sequences=num_sequences,
            trials=args.trials,
            seed=args.seed,
        )
        rows.append(result_row(args.vary, value, result))

        single_output = output_dir / f"{args.vary}_{value}.json"
        single_output.write_text(json.dumps(result.to_json_dict(), indent=2), encoding="utf-8")
        print(
            f"{args.vary}={value}: baseline SER={result.baseline.sequence_error_rate:.6f}, "
            f"permutation SER={result.permutation.sequence_error_rate:.6f}"
        )

    csv_path = output_dir / "summary.csv"
    md_path = output_dir / "summary.md"
    write_csv(rows, csv_path)
    write_markdown(rows, args.vary, md_path)

    for baseline_key, permutation_key, filename_stem, label in METRICS:
        plot_metric(
            rows=rows,
            vary=args.vary,
            baseline_key=baseline_key,
            permutation_key=permutation_key,
            ylabel=label,
            output_path=output_dir / f"{filename_stem}.png",
        )

    plot_combined(rows, args.vary, output_dir / "combined_metrics.png")
    print(f"wrote batch outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
