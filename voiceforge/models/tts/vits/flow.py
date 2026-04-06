"""VITS Normalizing Flow: invertible transformation between prior and posterior."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from voiceforge.models.tts.vits.modules import WaveNetResidualBlock


class ResidualCouplingLayer(nn.Module):
    """Single affine coupling layer for the normalizing flow.

    Splits input along channel dimension, uses one half to predict
    affine parameters for the other half.
    """

    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int = 5,
        dilation_rate: int = 1,
        n_layers: int = 4,
        gin_channels: int = 0,
        mean_only: bool = True,
    ) -> None:
        super().__init__()
        self.half_channels = channels // 2
        self.mean_only = mean_only

        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.enc = WaveNetResidualBlock(
            hidden_channels, kernel_size, dilation_rate, n_layers,
            gin_channels=gin_channels,
        )
        out_channels = self.half_channels if mean_only else self.half_channels * 2
        self.post = nn.Conv1d(hidden_channels, out_channels, 1)
        self.post.weight.data.zero_()
        self.post.bias.data.zero_()

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: Optional[torch.Tensor] = None,
        reverse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, C, T]
            x_mask: [B, 1, T]
            g: Optional speaker conditioning.
            reverse: If True, run inverse transform.

        Returns:
            Tuple of (output, log_det_jacobian).
        """
        x0, x1 = x.split(self.half_channels, dim=1)

        h = self.pre(x0) * x_mask
        h = self.enc(h, x_mask, g=g)
        stats = self.post(h) * x_mask

        if self.mean_only:
            m = stats
            logs = torch.zeros_like(m)
        else:
            m, logs = stats.split(self.half_channels, dim=1)

        if not reverse:
            x1 = m + x1 * torch.exp(logs) * x_mask
            logdet = logs.sum(dim=[1, 2])
        else:
            x1 = (x1 - m) * torch.exp(-logs) * x_mask
            logdet = -logs.sum(dim=[1, 2])

        x = torch.cat([x0, x1], dim=1)
        return x, logdet


class ResidualCouplingBlock(nn.Module):
    """Stack of residual coupling layers with alternating splits.

    Args:
        channels: Latent channels.
        hidden_channels: WaveNet hidden channels.
        kernel_size: WaveNet kernel size.
        dilation_rate: WaveNet dilation rate.
        n_layers: WaveNet layers per coupling layer.
        n_flows: Number of coupling layers.
        gin_channels: Speaker conditioning channels.
    """

    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int = 5,
        dilation_rate: int = 1,
        n_layers: int = 4,
        n_flows: int = 4,
        gin_channels: int = 0,
    ) -> None:
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(
                ResidualCouplingLayer(
                    channels, hidden_channels, kernel_size,
                    dilation_rate, n_layers, gin_channels=gin_channels,
                )
            )

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: Optional[torch.Tensor] = None,
        reverse: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, C, T]
            x_mask: [B, 1, T]
            g: Optional speaker conditioning.
            reverse: If True, run inverse flow.

        Returns:
            Transformed tensor [B, C, T].
        """
        if not reverse:
            for flow in self.flows:
                x, _ = flow(x, x_mask, g=g, reverse=False)
                # Flip channels for next layer
                x = torch.flip(x, dims=[1])
        else:
            for flow in reversed(self.flows):
                x = torch.flip(x, dims=[1])
                x, _ = flow(x, x_mask, g=g, reverse=True)

        return x
