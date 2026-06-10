from __future__ import annotations

import torch
from torch import nn


class AttentionPooling(nn.Module):
    """Additive attention over the temporal dimension."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.Tanh(),
            nn.Linear(input_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = torch.softmax(self.score(x), dim=1)
        pooled = torch.sum(weights * x, dim=1)
        return pooled, weights.squeeze(-1)


class LandmarkLSTM(nn.Module):
    """Landmark sequence classifier.

    Input shape: (batch, T=30, features=192)
    Features: 21 hand landmarks * xyz * 2 hands + 33 pose landmarks * xy.
    """

    def __init__(
        self,
        num_classes: int,
        input_dim: int = 192,
        hidden_dim: int = 128,
        projection_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.projection_dim = projection_dim
        self.num_layers = num_layers
        self.dropout = dropout
        recurrent_output_dim = (projection_dim if projection_dim > 0 else hidden_dim) * 2

        self.input_norm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
            proj_size=projection_dim,
        )
        self.attention = AttentionPooling(recurrent_output_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(recurrent_output_dim),
            nn.Dropout(dropout),
            nn.Linear(recurrent_output_dim, num_classes),
        )

    @property
    def config(self) -> dict[str, int | float]:
        return {
            "num_classes": self.num_classes,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "projection_dim": self.projection_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        sequence, _ = self.lstm(x)
        pooled, _ = self.attention(sequence)
        return self.classifier(pooled)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=-1)


def build_model_from_checkpoint(
    checkpoint: dict,
    num_classes: int,
    input_dim: int = 192,
) -> LandmarkLSTM:
    config = dict(checkpoint.get("model_config", {}))
    config.setdefault("num_classes", num_classes)
    config.setdefault("input_dim", input_dim)
    return LandmarkLSTM(**config)
