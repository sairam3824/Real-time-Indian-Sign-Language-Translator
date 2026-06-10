from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch

from src.data import load_label_map
from src.landmarks import resample_sequence
from src.model import build_model_from_checkpoint


class TorchPredictor:
    def __init__(
        self,
        checkpoint_path: Path,
        label_map_path: Path,
        sequence_length: int = 30,
        device: str | None = None,
    ) -> None:
        _, self.index_to_label = load_label_map(label_map_path)
        self.sequence_length = sequence_length
        default_device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device or default_device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if "sequence_length" in checkpoint:
            self.sequence_length = int(checkpoint["sequence_length"])
        state_dict = checkpoint.get("model_state", checkpoint)
        self.model = build_model_from_checkpoint(checkpoint, num_classes=len(self.index_to_label))
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        self.frames: deque[np.ndarray] = deque(maxlen=self.sequence_length)

    @torch.no_grad()
    def update(self, features: np.ndarray) -> list[tuple[str, float]]:
        self.frames.append(features.astype(np.float32))
        if len(self.frames) < self.sequence_length:
            return []
        sequence = resample_sequence(np.stack(self.frames), self.sequence_length)
        tensor = torch.from_numpy(sequence).unsqueeze(0).to(self.device)
        probs = self.model.predict_proba(tensor).squeeze(0).cpu().numpy()
        top = probs.argsort()[-3:][::-1]
        return [(self.index_to_label[int(index)], float(probs[index])) for index in top]
