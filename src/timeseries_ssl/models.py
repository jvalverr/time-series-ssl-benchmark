"""A single backbone supports supervised training and SSL transfer experiments."""
from copy import deepcopy

import torch
from torch import nn


class ConvEncoder(nn.Module):
    """Compact 1D CNN. Adaptive pooling yields fixed-sized representations."""

    def __init__(self, channels: int = 9, embedding_dim: int = 128) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.features = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, embedding_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("Expected [batch, channels, time]")
        return self.features(x).squeeze(-1)


class Classifier(nn.Module):
    def __init__(self, encoder: ConvEncoder, n_classes: int = 6, freeze: bool = False):
        super().__init__()
        self.encoder = deepcopy(encoder)
        self.head = nn.Linear(self.encoder.embedding_dim, n_classes)
        self.freeze = freeze
        if freeze:
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(False)
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.encoder.eval()  # No BatchNorm statistic drift during linear probing.
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


class SimCLR(nn.Module):
    def __init__(self, encoder: ConvEncoder, projection_dim: int = 64):
        super().__init__()
        self.encoder = encoder
        embedding_dim = encoder.embedding_dim
        self.projector = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim), nn.ReLU(),
            nn.Linear(embedding_dim, projection_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(self.encoder(x))
