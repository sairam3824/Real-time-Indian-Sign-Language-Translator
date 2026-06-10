#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import coremltools as ct
import torch

import _bootstrap  # noqa: F401
from src.data import load_label_map
from src.model import build_model_from_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export LandmarkLSTM to CoreML for macOS inference."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("models/landmark_lstm/best.pt"))
    parser.add_argument("--labels", type=Path, default=Path("models/landmark_lstm/labels.json"))
    parser.add_argument("--output", type=Path, default=Path("models/ISLLandmarkLSTM.mlpackage"))
    parser.add_argument("--sequence-length", type=int, default=30)
    args = parser.parse_args()

    label_to_index, index_to_label = load_label_map(args.labels)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    sequence_length = int(checkpoint.get("sequence_length", args.sequence_length))
    model = build_model_from_checkpoint(checkpoint, num_classes=len(label_to_index))
    model.load_state_dict(checkpoint.get("model_state", checkpoint))
    model.eval()

    example = torch.zeros(1, sequence_length, 192)
    traced = torch.jit.trace(model, example)
    classifier_config = ct.ClassifierConfig(
        class_labels=[index_to_label[i] for i in range(len(index_to_label))],
        predicted_feature_name="gloss",
        predicted_probabilities_output="probabilities",
    )
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="landmarks", shape=example.shape)],
        classifier_config=classifier_config,
        minimum_deployment_target=ct.target.macOS13,
        compute_units=ct.ComputeUnit.ALL,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
