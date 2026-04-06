"""Common neural network modules for VITS: WaveNet residual blocks, etc."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class WaveNetResidualBlock(nn.Module):
    """WaveNet-style gated residual block with dilated convolutions.

    Used in both the Posterior Encoder and the Flow coupling layers.
    """

    def __init__(
        self,
        hidden_channels: int,
        kernel_size: int = 5,
        dilation_rate: int = 1,
        n_layers: int = 4,
        gin_channels: int = 0,
        p_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers

        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        self.drop = nn.Dropout(p_dropout)

        if gin_channels > 0:
            self.cond_layer = nn.Conv1d(gin_channels, 2 * hidden_channels * n_layers, 1)

        for i in range(n_layers):
            dilation = dilation_rate ** i
            padding = (kernel_size * dilation - dilation) // 2
            self.in_layers.append(
                nn.Conv1d(hidden_channels, 2 * hidden_channels, kernel_size,
                          dilation=dilation, padding=padding)
            )
            if i < n_layers - 1:
                res_skip_channels = 2 * hidden_channels
            else:
                res_skip_channels = hidden_channels
            self.res_skip_layers.append(nn.Conv1d(hidden_channels, res_skip_channels, 1))

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, C, T]
            x_mask: [B, 1, T]
            g: Optional conditioning [B, gin_channels, 1] or [B, gin_channels, T]

        Returns:
            Output [B, C, T]
        """
        output = torch.zeros_like(x)

        if g is not None and hasattr(self, "cond_layer"):
            g = self.cond_layer(g)

        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            if g is not None:
                cond_offset = i * 2 * self.hidden_channels
                g_l = g[:, cond_offset: cond_offset + 2 * self.hidden_channels, :]
                if g_l.shape[-1] == 1:
                    g_l = g_l.expand_as(x_in)
                x_in = x_in + g_l

            # Gated activation
            t_act = torch.tanh(x_in[:, :self.hidden_channels, :])
            s_act = torch.sigmoid(x_in[:, self.hidden_channels:, :])
            acts = self.drop(t_act * s_act)

            res_skip = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                x = (x + res_skip[:, :self.hidden_channels, :]) * x_mask
                output = output + res_skip[:, self.hidden_channels:, :]
            else:
                output = output + res_skip

        return output * x_mask


class LayerNorm(nn.Module):
    """Channel-wise Layer Normalization for 1D sequences."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma.unsqueeze(-1) * x + self.beta.unsqueeze(-1)


def sequence_mask(length: torch.Tensor, max_length: Optional[int] = None) -> torch.Tensor:
    """Create boolean mask from sequence lengths.

    Args:
        length: [B] integer lengths.
        max_length: Maximum length. If None, uses length.max().

    Returns:
        [B, max_length] boolean mask.
    """
    if max_length is None:
        max_length = length.max().item()
    ids = torch.arange(max_length, device=length.device)
    return ids.unsqueeze(0) < length.unsqueeze(1)


def generate_path(duration: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Generate alignment path from durations.

    Args:
        duration: [B, 1, T_text] integer durations.
        mask: [B, 1, T_mel] output mask.

    Returns:
        [B, T_text, T_mel] hard alignment matrix.
    """
    b, _, t_text = duration.shape
    t_mel = mask.shape[2]

    cum_duration = torch.cumsum(duration.squeeze(1), dim=1)  # [B, T_text]

    path = torch.zeros(b, t_text, t_mel, device=duration.device)
    for i in range(t_text):
        start = cum_duration[:, i - 1] if i > 0 else torch.zeros(b, device=duration.device)
        end = cum_duration[:, i]
        for batch_idx in range(b):
            s = int(start[batch_idx].item())
            e = int(end[batch_idx].item())
            if s < t_mel and e <= t_mel:
                path[batch_idx, i, s:e] = 1.0

    return path
