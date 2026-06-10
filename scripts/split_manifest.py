#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified train/val/test manifests.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.val < 0 or args.test < 0 or args.val + args.test >= 1:
        raise SystemExit("--val and --test must be non-negative and sum to less than 1.0")

    rows = list(csv.DictReader(args.manifest.open("r", newline="")))
    if not rows:
        raise SystemExit(f"No rows found in manifest: {args.manifest}")

    by_gloss: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_gloss[row["gloss"]].append(row)

    random.seed(args.seed)
    splits = {"train": [], "val": [], "test": []}
    for gloss_rows in by_gloss.values():
        random.shuffle(gloss_rows)
        n = len(gloss_rows)
        test_n = max(1, round(n * args.test)) if n >= 3 else 0
        val_n = max(1, round(n * args.val)) if n >= 3 else 0
        splits["test"].extend(gloss_rows[:test_n])
        splits["val"].extend(gloss_rows[test_n : test_n + val_n])
        splits["train"].extend(gloss_rows[test_n + val_n :])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else ["path", "gloss", "split", "source", "flip_safe"]
    if "split" not in fieldnames:
        fieldnames.append("split")
    for split, split_rows in splits.items():
        path = args.output_dir / f"{split}.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in split_rows:
                row["split"] = split
                writer.writerow(row)
        print(f"{split}: {len(split_rows)} rows -> {path}")


if __name__ == "__main__":
    main()
