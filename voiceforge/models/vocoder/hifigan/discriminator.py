"""HiFi-GAN Discriminators: Multi-Period (MPD) + Multi-Scale (MSD)."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PeriodDiscriminator(nn.Module):
    """Single sub-discriminator operating on a specific period."""

    def __init__(self, period: int) -> None:
        super().__init__()
        self.period = period
        channels = [1, 32, 128, 512, 1024, 1024]

        self.convs = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.convs.append(
                nn.utils.parametrizations.weight_norm(
                    nn.Conv2d(
                        channels[i], channels[i + 1],
                        (5, 1), stride=(3, 1), padding=(2, 0),
                    )
                )
            )
        self.conv_post = nn.utils.parametrizations.weight_norm(
            nn.Conv2d(1024, 1, (3, 1), padding=(1, 0))
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x: [B, 1, T] waveform.

        Returns:
            Tuple of (output, feature_maps).
        """
        fmap = []
        B, C, T = x.shape

        # Reshape to 2D: [B, 1, T//period, period]
        if T % self.period != 0:
            pad_size = self.period - (T % self.period)
            x = F.pad(x, (0, pad_size), "reflect")
            T = T + pad_size
        x = x.view(B, C, T // self.period, self.period)

        for conv in self.convs:
            x = conv(x)
            x = F.leaky_relu(x, 0.1)
            fmap.append(x)

        x = self.conv_post(x)
        fmap.append(x)
        return x.flatten(1, -1), fmap


class MultiPeriodDiscriminator(nn.Module):
    """Multi-Period Discriminator (MPD): captures periodic patterns."""

    def __init__(self, periods: List[int] | None = None) -> None:
        super().__init__()
        if periods is None:
            periods = [2, 3, 5, 7, 11]
        self.discriminators = nn.ModuleList(
            [PeriodDiscriminator(p) for p in periods]
        )

    def forward(
        self, y: torch.Tensor, y_hat: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor],
               List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        """
        Args:
            y: [B, 1, T] real audio.
            y_hat: [B, 1, T] generated audio.

        Returns:
            (real_outputs, fake_outputs, real_fmaps, fake_fmaps)
        """
        real_outputs, fake_outputs = [], []
        real_fmaps, fake_fmaps = [], []

        for d in self.discriminators:
            r_out, r_fmap = d(y)
            f_out, f_fmap = d(y_hat)
            real_outputs.append(r_out)
            fake_outputs.append(f_out)
            real_fmaps.append(r_fmap)
            fake_fmaps.append(f_fmap)

        return real_outputs, fake_outputs, real_fmaps, fake_fmaps


class ScaleDiscriminator(nn.Module):
    """Single sub-discriminator at one scale."""

    def __init__(self, use_spectral_norm: bool = False) -> None:
        super().__init__()
        norm_fn = nn.utils.parametrizations.spectral_norm if use_spectral_norm \
            else nn.utils.parametrizations.weight_norm

        self.convs = nn.ModuleList([
            norm_fn(nn.Conv1d(1, 128, 15, padding=7)),
            norm_fn(nn.Conv1d(128, 128, 41, stride=2, groups=4, padding=20)),
            norm_fn(nn.Conv1d(128, 256, 41, stride=2, groups=16, padding=20)),
            norm_fn(nn.Conv1d(256, 512, 41, stride=4, groups=16, padding=20)),
            norm_fn(nn.Conv1d(512, 1024, 41, stride=4, groups=16, padding=20)),
            norm_fn(nn.Conv1d(1024, 1024, 5, padding=2)),
        ])
        self.conv_post = norm_fn(nn.Conv1d(1024, 1, 3, padding=1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fmap = []
        for conv in self.convs:
            x = conv(x)
            x = F.leaky_relu(x, 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return x.flatten(1, -1), fmap


class MultiScaleDiscriminator(nn.Module):
    """Multi-Scale Discriminator (MSD): captures patterns at different scales."""

    def __init__(self) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList([
            ScaleDiscriminator(use_spectral_norm=True),
            ScaleDiscriminator(),
            ScaleDiscriminator(),
        ])
        self.pooling = nn.ModuleList([
            nn.Identity(),
            nn.AvgPool1d(4, 2, padding=2),
            nn.AvgPool1d(4, 2, padding=2),
        ])

    def forward(
        self, y: torch.Tensor, y_hat: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor],
               List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        real_outputs, fake_outputs = [], []
        real_fmaps, fake_fmaps = [], []

        for d, pool in zip(self.discriminators, self.pooling):
            y_d = pool(y)
            y_hat_d = pool(y_hat)
            r_out, r_fmap = d(y_d)
            f_out, f_fmap = d(y_hat_d)
            real_outputs.append(r_out)
            fake_outputs.append(f_out)
            real_fmaps.append(r_fmap)
            fake_fmaps.append(f_fmap)

        return real_outputs, fake_outputs, real_fmaps, fake_fmaps
