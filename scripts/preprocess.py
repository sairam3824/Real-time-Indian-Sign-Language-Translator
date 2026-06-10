#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tqdm import tqdm

import _bootstrap  # noqa: F401
from src.landmarks import extract_clip

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def infer_gloss(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    if len(rel.parts) > 1:
        return rel.parts[0]
    return path.stem.split("_")[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract MediaPipe hand+pose landmarks from ISL clips."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Folder containing videos by gloss.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--target-fps", type=int, default=15)
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument(
        "--flip-safe-glosses",
        type=Path,
        help="Optional text file with one gloss per line that can safely be mirrored.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_dir = args.output_dir / "landmarks"
    feature_dir.mkdir(parents=True, exist_ok=True)

    flip_safe = set()
    if args.flip_safe_glosses:
        flip_safe = {
            line.strip()
            for line in args.flip_safe_glosses.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }

    videos = sorted(
        path for path in args.input_dir.rglob("*") if path.suffix.lower() in VIDEO_EXTENSIONS
    )
    manifest_path = args.output_dir / f"{args.split}.csv"
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["path", "gloss", "split", "source", "flip_safe"],
        )
        writer.writeheader()
        for video in tqdm(videos, desc="Extracting landmarks"):
            gloss = infer_gloss(video, args.input_dir)
            out = feature_dir / gloss / f"{video.stem}.npy"
            out.parent.mkdir(parents=True, exist_ok=True)
            sequence = extract_clip(video, target_fps=args.target_fps)
            import numpy as np

            np.save(out, sequence)
            writer.writerow(
                {
                    "path": out.relative_to(args.output_dir),
                    "gloss": gloss,
                    "split": args.split,
                    "source": str(video),
                    "flip_safe": str(gloss in flip_safe).lower(),
                }
            )

    print(f"Wrote {manifest_path} with {len(videos)} clips.")


if __name__ == "__main__":
    main()
