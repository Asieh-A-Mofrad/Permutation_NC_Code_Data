from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nested_permutation_repo import (  # noqa: E402
    NestedModelConfig,
    run_and_write_comparison,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare nested-tournament and nested-permutation under matched parameters.",
    )
    parser.add_argument("--c1", type=int, default=10)
    parser.add_argument("--c2", type=int, default=4)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=80)
    parser.add_argument("--retrieval-order", type=int, default=6)
    parser.add_argument("--num-sequences", type=int, default=50)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "experiments" / "results" / "comparison.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = NestedModelConfig(
        c1=args.c1,
        c2=args.c2,
        k=args.k,
        sequence_length=args.sequence_length,
        retrieval_order=args.retrieval_order,
    )

    result = run_and_write_comparison(
        config=config,
        num_sequences=args.num_sequences,
        trials=args.trials,
        seed=args.seed,
        output_path=args.output,
    )

    print(f"wrote comparison result to {args.output.resolve()}")
    print(f"baseline SER: {result.baseline.sequence_error_rate:.6f}")
    print(f"permutation SER: {result.permutation.sequence_error_rate:.6f}")
    print(f"baseline CER: {result.baseline.component_error_rate:.6f}")
    print(f"permutation CER: {result.permutation.component_error_rate:.6f}")


if __name__ == "__main__":
    main()
