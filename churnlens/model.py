"""PyTorch architecture for tabular churn classification."""

from __future__ import annotations

import torch
from torch import nn


class ChurnMLP(nn.Module):
    """A small, regularized multilayer perceptron for tabular churn risk.

    The network returns raw logits; training uses ``BCEWithLogitsLoss`` and
    inference applies a sigmoid.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: tuple[float, ...] = (0.25, 0.15),
    ) -> None:
        super().__init__()
        if len(hidden_dims) != len(dropout):
            raise ValueError("hidden_dims and dropout must have the same length")
        if not hidden_dims:
            raise ValueError("at least one hidden layer is required")

        layers: list[nn.Module] = []
        previous = input_dim
        for width, drop in zip(hidden_dims, dropout, strict=True):
            layers.extend(
                [
                    nn.Linear(previous, width),
                    nn.BatchNorm1d(width),
                    nn.ReLU(),
                    nn.Dropout(drop),
                ]
            )
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
