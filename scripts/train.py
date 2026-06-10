#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import _bootstrap  # noqa: F401
from src.data import LandmarkDataset, write_label_map
from src.model import LandmarkLSTM


def run_epoch(model, loader, criterion, device, optimizer=None) -> tuple[float, float]:
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    correct = 0
    count = 0
    for x, y in tqdm(loader, leave=False):
        x = x.to(device)
        y = y.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        if train:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total_loss += float(loss.item()) * len(x)
        correct += int((logits.argmax(dim=-1) == y).sum().item())
        count += len(x)
    return total_loss / max(count, 1), correct / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LandmarkLSTM for isolated ISL glosses.")
    parser.add_argument("--train-manifest", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--val-manifest", type=Path, default=Path("data/processed/val.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/landmark_lstm"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=30)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = LandmarkDataset(args.train_manifest, args.sequence_length, augment=True)
    val_ds = LandmarkDataset(
        args.val_manifest,
        args.sequence_length,
        augment=False,
        label_to_index=train_ds.label_to_index,
    )
    write_label_map(args.output_dir / "labels.json", train_ds.label_to_index)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = LandmarkLSTM(num_classes=len(train_ds.label_to_index)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_acc = 0.0
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(row)
        print(json.dumps(row))

        if val_acc > best_acc:
            best_acc = val_acc
            stale = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": model.config,
                    "label_to_index": train_ds.label_to_index,
                    "sequence_length": args.sequence_length,
                    "val_acc": val_acc,
                },
                args.output_dir / "best.pt",
            )
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping after {epoch} epochs. Best val_acc={best_acc:.4f}")
                break

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    main()
