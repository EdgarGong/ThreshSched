#!/usr/bin/env python3
"""Sample records from a large JSONL file without loading it into memory."""

from __future__ import annotations

import argparse
import random
from pathlib import Path


DEFAULT_INPUT = Path(
    "/ssd/gpy/datasets/GLM-5.1-Reasoning-1M-Cleaned/main.jsonl"
)
DEFAULT_OUTPUT = Path(
    "/ssd/gpy/datasets/GLM-5.1-Reasoning-1M-Cleaned/sample_50000.jsonl"
)


def count_lines(path: Path) -> int:
    total = 0
    with path.open("rb") as f:
        for _ in f:
            total += 1
    return total


def sample_jsonl(input_path: Path, output_path: Path, num_samples: int, seed: int) -> None:
    if num_samples <= 0:
        raise ValueError("--num-samples must be positive")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    total_lines = count_lines(input_path)
    if num_samples > total_lines:
        raise ValueError(
            f"Requested {num_samples} samples, but input only has {total_lines} lines"
        )

    rng = random.Random(seed)
    selected = set(rng.sample(range(total_lines), num_samples))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_suffix(output_path.suffix + ".tmp")

    written = 0
    with input_path.open("rb") as src, tmp_output.open("wb") as dst:
        for idx, line in enumerate(src):
            if idx in selected:
                dst.write(line)
                written += 1

    if written != num_samples:
        tmp_output.unlink(missing_ok=True)
        raise RuntimeError(f"Expected to write {num_samples} lines, wrote {written}")

    tmp_output.replace(output_path)
    print(f"input: {input_path}")
    print(f"total lines: {total_lines}")
    print(f"sampled lines: {written}")
    print(f"seed: {seed}")
    print(f"output: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Uniformly sample JSONL records without replacement."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--num-samples", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20260513)
    args = parser.parse_args()

    sample_jsonl(args.input, args.output, args.num_samples, args.seed)


if __name__ == "__main__":
    main()
