"""VITS Duration Predictor: predicts phoneme durations using stochastic duration predictor."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DurationPredictor(nn.Module):
    """Deterministic duration predictor.

    Predicts log-duration for each phoneme using a stack of
    convolution + layer-norm + ReLU layers.

    Args:
        in_channels: Input channels.
        filter_channels: Hidden channels.
        kernel_size: Conv kernel size.
        n_layers: Number of conv layers.
        p_dropout: Dropout rate.
        gin_channels: Speaker conditioning channels.
    """

    def __init__(
        self,
        in_channels: int,
        filter_channels: int = 256,
        kernel_size: int = 3,
        n_layers: int = 2,
        p_dropout: float = 0.5,
        gin_channels: int = 0,
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for i in range(n_layers):
            ch_in = in_channels if i == 0 else filter_channels
            self.convs.append(
                nn.Conv1d(ch_in, filter_channels, kernel_size, padding=kernel_size // 2)
            )
            self.norms.append(nn.LayerNorm(filter_channels))

        self.proj = nn.Conv1d(filter_channels, 1, 1)
        self.drop = nn.Dropout(p_dropout)

        if gin_channels > 0:
            self.cond = nn.Conv1d(gin_channels, in_channels, 1)

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, C, T] encoded text features.
            x_mask: [B, 1, T]
            g: Optional speaker conditioning [B, gin_channels, 1].

        Returns:
            Log-duration predictions [B, 1, T].
        """
        if g is not None and hasattr(self, "cond"):
            x = x + self.cond(g)

        for conv, norm in zip(self.convs, self.norms):
            x = conv(x * x_mask)
            x = x.transpose(1, 2)  # [B, T, C] for LayerNorm
            x = norm(x)
            x = x.transpose(1, 2)  # [B, C, T]
            x = F.relu(x)
            x = self.drop(x)

        return self.proj(x) * x_mask


class StochasticDurationPredictor(nn.Module):
    """Stochastic duration predictor using normalizing flows.

    Models duration as a distribution rather than point estimate,
    enabling more natural rhythm variation.

    Args:
        in_channels: Input channels.
        hidden_channels: Hidden dimension.
        kernel_size: Conv kernel size.
        n_flows: Number of flow layers.
        gin_channels: Speaker conditioning channels.
        p_dropout: Dropout rate.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 192,
        kernel_size: int = 3,
        n_flows: int = 4,
        gin_channels: int = 0,
        p_dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.pre = nn.Conv1d(in_channels, hidden_channels, 1)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(3):
            self.convs.append(
                nn.Conv1d(hidden_channels, hidden_channels, kernel_size,
                          padding=kernel_size // 2)
            )
            self.norms.append(nn.LayerNorm(hidden_channels))

        self.proj = nn.Conv1d(hidden_channels, 1, 1)
        self.drop = nn.Dropout(p_dropout)

        if gin_channels > 0:
            self.cond = nn.Conv1d(gin_channels, hidden_channels, 1)

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict log-durations.

        For simplicity, this implementation uses the deterministic path.
        The stochastic path (training with flow) can be added for
        more natural duration variation.

        Returns:
            [B, 1, T] log-duration predictions.
        """
        x = self.pre(x)

        if g is not None and hasattr(self, "cond"):
            x = x + self.cond(g)

        for conv, norm in zip(self.convs, self.norms):
            x = conv(x * x_mask)
            x = x.transpose(1, 2)
            x = norm(x)
            x = x.transpose(1, 2)
            x = F.relu(x)
            x = self.drop(x)

        return self.proj(x) * x_mask
