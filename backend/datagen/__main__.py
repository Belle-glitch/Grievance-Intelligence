"""Command-line entry point for the offline synthetic data generator."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq

from backend.datagen.generate import ROOT, generate


def print_examples(directory: Path, count: int) -> None:
    if count == 0:
        return
    rows = pq.read_table(
        directory / "complaints.parquet", columns=["id", "lang_style", "text_raw"]
    ).to_pylist()
    print("\nSynthetic complaint examples")
    for index, style in enumerate(("hi", "en", "hinglish")):
        examples = [row for row in rows if row["lang_style"] == style]
        take = min(len(examples), count // 3 + int(index < count % 3))
        for i in range(take):
            row = examples[(2 * i + 1) * len(examples) // (2 * take)]
            print(f"[{style:8}] {row['id']}  {row['text_raw']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("small", "full"), default="small")
    parser.add_argument("--output", type=Path, help="Override the default output directory.")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--sample", type=int, default=0, help="Print this many example complaints.")
    args = parser.parse_args()
    if args.sample < 0:
        parser.error("--sample must be zero or positive")

    started = perf_counter()
    directory = generate(args.size, args.output, args.config)
    totals = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    print(
        f"Generated {totals['complaints']:,} synthetic complaints in {perf_counter() - started:.2f}s."
    )
    print(f"Dataset: {directory.resolve()}")
    print(
        f"Languages: {totals['language_counts']}  |  "
        f"Duplicates: {totals['duplicate_pairs']:,}  |  Repeats: {totals['repeat_pairs']:,}  |  "
        f"Rows with planted identifiers: {totals['rows_with_planted_pii']:,}"
    )
    print_examples(directory, args.sample)


if __name__ == "__main__":
    main()
