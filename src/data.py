from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.landmarks import FEATURE_DIM, HAND_LANDMARKS, POSE_LANDMARKS, resample_sequence


class LandmarkDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        sequence_length: int = 30,
        augment: bool = False,
        label_to_index: dict[str, int] | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        self.sequence_length = sequence_length
        self.augment = augment
        self.rows = read_manifest(self.manifest_path)
        if not self.rows:
            raise ValueError(f"Manifest contains no rows: {self.manifest_path}")
        labels = sorted({row["gloss"] for row in self.rows})
        self.label_to_index = label_to_index or {label: idx for idx, label in enumerate(labels)}
        self.index_to_label = {idx: label for label, idx in self.label_to_index.items()}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        path = Path(row["path"])
        if not path.is_absolute():
            path = self.root / path
        sequence = np.load(path).astype(np.float32)

        if self.augment:
            sequence = random_temporal_crop(sequence, min_ratio=0.75)
            if row.get("flip_safe", "false").lower() == "true" and random.random() < 0.5:
                sequence = mirror_landmarks(sequence)

        sequence = resample_sequence(sequence, self.sequence_length)
        label = self.label_to_index[row["gloss"]]
        return torch.from_numpy(sequence), torch.tensor(label, dtype=torch.long)


def read_manifest(path: Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "gloss"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise ValueError(f"Manifest {path} is missing required column(s): {missing_text}")
        return list(reader)


def write_label_map(path: Path, label_to_index: dict[str, int]) -> None:
    payload = {
        "label_to_index": label_to_index,
        "index_to_label": {str(index): label for label, index in label_to_index.items()},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_label_map(path: Path) -> tuple[dict[str, int], dict[int, str]]:
    payload = json.loads(path.read_text())
    label_to_index = {label: int(index) for label, index in payload["label_to_index"].items()}
    index_to_label = {int(index): label for index, label in payload["index_to_label"].items()}
    return label_to_index, index_to_label


def random_temporal_crop(sequence: np.ndarray, min_ratio: float = 0.75) -> np.ndarray:
    if len(sequence) <= 2:
        return sequence
    crop_len = random.randint(max(2, int(len(sequence) * min_ratio)), len(sequence))
    start = random.randint(0, len(sequence) - crop_len)
    return sequence[start : start + crop_len]


def mirror_landmarks(sequence: np.ndarray) -> np.ndarray:
    mirrored = sequence.copy()
    left_start = 0
    right_start = HAND_LANDMARKS * 3
    pose_start = HAND_LANDMARKS * 3 * 2

    left = mirrored[:, left_start:right_start].copy()
    right = mirrored[:, right_start:pose_start].copy()
    mirrored[:, left_start:right_start] = right
    mirrored[:, right_start:pose_start] = left

    for start in (left_start, right_start):
        hand = mirrored[:, start : start + HAND_LANDMARKS * 3].reshape(-1, HAND_LANDMARKS, 3)
        hand[:, :, 0] *= -1.0
        mirrored[:, start : start + HAND_LANDMARKS * 3] = hand.reshape(-1, HAND_LANDMARKS * 3)

    pose = mirrored[:, pose_start:].reshape(-1, POSE_LANDMARKS, 2)
    pose[:, :, 0] *= -1.0
    mirrored[:, pose_start:] = pose.reshape(-1, POSE_LANDMARKS * 2)
    return mirrored.astype(np.float32)
