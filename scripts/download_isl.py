#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path


SOURCES = {
    "include": {
        "name": "AI4Bharat INCLUDE",
        "code_url": "https://github.com/AI4Bharat/INCLUDE",
        "paper": "https://doi.org/10.1145/3394171.3413528",
        "note": (
            "INCLUDE's public GitHub repository is MIT licensed for code, but the dataset files "
            "are not reliably available through a stable direct URL from this script. Download the "
            "dataset only after reviewing the dataset terms from the authors/source page."
        ),
    },
    "alphabet-github": {
        "name": "Indian Sign Language Alphabet Dataset",
        "url": (
            "https://github.com/ayeshatasnim-h/Indian-Sign-Language-dataset/"
            "archive/refs/heads/main.zip"
        ),
        "license": "Apache-2.0 repository license",
        "note": (
            "Image alphabet dataset; useful for bootstrapping fingerspelling, "
            "not continuous signs."
        ),
    },
}


def download_zip(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, destination)
    return destination


def extract(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch or document public ISL dataset sources.")
    parser.add_argument("--source", choices=sorted(SOURCES), default="include")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--kaggle-slug",
        help="Optional Kaggle dataset slug to download via kaggle CLI.",
    )
    parser.add_argument(
        "--manual-path",
        type=Path,
        help="Already-downloaded dataset folder to copy/link.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = SOURCES[args.source].copy()
    metadata["downloaded_to"] = str(args.output_dir.resolve())

    if args.manual_path:
        target = args.output_dir / args.manual_path.name
        if target.exists():
            raise SystemExit(f"{target} already exists")
        shutil.copytree(args.manual_path, target)
        metadata["manual_path"] = str(args.manual_path)
        metadata["status"] = "copied_manual_dataset"
    elif args.kaggle_slug:
        command = [
            "kaggle",
            "datasets",
            "download",
            "-d",
            args.kaggle_slug,
            "-p",
            str(args.output_dir),
            "--unzip",
        ]
        subprocess.run(command, check=True)
        metadata["kaggle_slug"] = args.kaggle_slug
        metadata["status"] = "downloaded_with_kaggle_cli"
    elif args.source == "alphabet-github":
        zip_path = args.output_dir / "isl_alphabet_github.zip"
        download_zip(SOURCES[args.source]["url"], zip_path)
        extract(zip_path, args.output_dir / "isl_alphabet_github")
        metadata["status"] = "downloaded"
    else:
        metadata["status"] = "manual_license_review_required"
        print(metadata["note"], file=sys.stderr)
        print("Recommended next step:")
        print(
            "  python scripts/record.py --gloss HELLO --samples 30 "
            "--output-dir data/raw/self_recorded"
        )

    (args.output_dir / "DATASET_SOURCE.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
