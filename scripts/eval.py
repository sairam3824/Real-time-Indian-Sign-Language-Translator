#!/usr/bin/env python
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

import _bootstrap  # noqa: F401
from src.data import LandmarkDataset, load_label_map
from src.model import build_model_from_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate accuracy and latency for LandmarkLSTM.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/landmark_lstm/best.pt"))
    parser.add_argument("--labels", type=Path, default=Path("models/landmark_lstm/labels.json"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latency-runs", type=int, default=300)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    label_to_index, index_to_label = load_label_map(args.labels)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    sequence_length = int(checkpoint.get("sequence_length", 30))
    dataset = LandmarkDataset(
        args.test_manifest,
        sequence_length=sequence_length,
        augment=False,
        label_to_index=label_to_index,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    model = build_model_from_checkpoint(checkpoint, num_classes=len(label_to_index)).to(device)
    model.load_state_dict(checkpoint.get("model_state", checkpoint))
    model.eval()

    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            y_true.extend(y.numpy().tolist())
            y_pred.extend(logits.argmax(dim=-1).cpu().numpy().tolist())

    labels = [index_to_label[i] for i in range(len(index_to_label))]
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(labels))),
            target_names=labels,
            zero_division=0,
        )
    )

    sample = torch.from_numpy(np.zeros((1, sequence_length, 192), dtype=np.float32)).to(device)
    with torch.no_grad():
        for _ in range(20):
            _ = model(sample)
        if device.type == "mps":
            torch.mps.synchronize()
        start = time.perf_counter()
        for _ in range(args.latency_runs):
            _ = model(sample)
        if device.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - start

    per_clip_ms = elapsed / args.latency_runs * 1000
    windows_per_sec = 1000 / per_clip_ms
    print(
        f"Latency: {per_clip_ms:.2f} ms/{sequence_length}-frame window "
        f"({windows_per_sec:.1f} windows/sec)"
    )
    throughput = windows_per_sec * sequence_length
    print(f"Equivalent throughput: {throughput:.1f} frames/sec on {device.type}")


if __name__ == "__main__":
    main()
