"""VITS Posterior Encoder: WaveNet-based encoder for latent extraction from audio."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from voiceforge.models.tts.vits.modules import WaveNetResidualBlock


class PosteriorEncoder(nn.Module):
    """Posterior encoder q(z|x_linear, spk).

    Encodes linear spectrogram into latent distribution parameters.
    Used during training to provide z samples from the posterior.

    Args:
        in_channels: Input channels (n_fft//2 + 1 for linear spec).
        out_channels: Latent dimension (inter_channels).
        hidden_channels: WaveNet hidden dimension.
        kernel_size: WaveNet conv kernel size.
        dilation_rate: WaveNet dilation rate.
        n_layers: Number of WaveNet layers.
        gin_channels: Speaker conditioning channels (0 = no conditioning).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        kernel_size: int = 5,
        dilation_rate: int = 1,
        n_layers: int = 16,
        gin_channels: int = 0,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels

        self.pre = nn.Conv1d(in_channels, hidden_channels, 1)
        self.enc = WaveNetResidualBlock(
            hidden_channels, kernel_size, dilation_rate, n_layers,
            gin_channels=gin_channels,
        )
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
        g: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, in_channels, T] linear spectrogram.
            x_lengths: [B] spectrogram lengths.
            g: [B, gin_channels, 1] speaker conditioning.

        Returns:
            Tuple of (z, m_q, logs_q, y_mask):
                - z: [B, out_channels, T] sampled latent
                - m_q: [B, out_channels, T] posterior mean
                - logs_q: [B, out_channels, T] posterior log-variance
                - y_mask: [B, 1, T] output mask
        """
        from voiceforge.models.tts.vits.modules import sequence_mask

        y_mask = sequence_mask(x_lengths, x.shape[2]).unsqueeze(1).float()

        x = self.pre(x) * y_mask
        x = self.enc(x, y_mask, g=g)

        stats = self.proj(x) * y_mask
        m_q, logs_q = stats.split(self.out_channels, dim=1)

        # Reparameterization trick
        z = m_q + torch.randn_like(m_q) * torch.exp(logs_q) * y_mask

        return z, m_q, logs_q, y_mask
