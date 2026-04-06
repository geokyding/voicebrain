"""HiFi-GAN Generator: standalone vocoder for mel-to-waveform synthesis.

This is the standalone version used with FastSpeech2 or AutoVC.
The VITS-internal decoder shares the same architecture but is integrated
directly into the VITS model.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from voiceforge.config.registry import VOCODER_REGISTRY
from voiceforge.models.vocoder.base import BaseVocoder

LRELU_SLOPE = 0.1


class ResBlock(nn.Module):
    """Multi-dilation residual block for HiFi-GAN."""

    def __init__(self, channels: int, kernel_size: int = 3, dilations: tuple = (1, 3, 5)) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        for d in dilations:
            self.convs1.append(
                nn.utils.parametrizations.weight_norm(
                    nn.Conv1d(channels, channels, kernel_size,
                              dilation=d, padding=(kernel_size * d - d) // 2)
                )
            )
            self.convs2.append(
                nn.utils.parametrizations.weight_norm(
                    nn.Conv1d(channels, channels, kernel_size,
                              dilation=1, padding=(kernel_size - 1) // 2)
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for c in self.convs1:
            nn.utils.parametrize.remove_parametrizations(c, "weight")
        for c in self.convs2:
            nn.utils.parametrize.remove_parametrizations(c, "weight")


@VOCODER_REGISTRY.register("hifigan_v1")
class HiFiGANGenerator(BaseVocoder):
    """HiFi-GAN V1 Generator (standalone vocoder).

    Args:
        n_mels: Input mel channels.
        upsample_rates: Upsampling factors per stage.
        upsample_initial_channel: Initial hidden channels.
        upsample_kernel_sizes: Transposed conv kernel sizes.
        resblock_kernel_sizes: MRF block kernel sizes.
        resblock_dilation_sizes: MRF block dilation rates.
    """

    def __init__(
        self,
        n_mels: int = 80,
        upsample_rates: List[int] | None = None,
        upsample_initial_channel: int = 512,
        upsample_kernel_sizes: List[int] | None = None,
        resblock_kernel_sizes: List[int] | None = None,
        resblock_dilation_sizes: List[List[int]] | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        if upsample_rates is None:
            upsample_rates = [8, 8, 2, 2]
        if upsample_kernel_sizes is None:
            upsample_kernel_sizes = [16, 16, 4, 4]
        if resblock_kernel_sizes is None:
            resblock_kernel_sizes = [3, 7, 11]
        if resblock_dilation_sizes is None:
            resblock_dilation_sizes = [[1, 3, 5], [1, 3, 5], [1, 3, 5]]

        self.num_upsamples = len(upsample_rates)
        self.conv_pre = nn.Conv1d(n_mels, upsample_initial_channel, 7, padding=3)

        self.ups = nn.ModuleList()
        ch = upsample_initial_channel
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                nn.utils.parametrizations.weight_norm(
                    nn.ConvTranspose1d(ch, ch // 2, k, stride=u, padding=(k - u) // 2)
                )
            )
            ch = ch // 2

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            res_ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(ResBlock(res_ch, k, tuple(d)))

        self.conv_post = nn.Conv1d(ch, 1, 7, padding=3)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Forward pass for training.

        Args:
            mel: [B, n_mels, T] mel spectrogram.

        Returns:
            [B, 1, T_wav] waveform.
        """
        x = self.conv_pre(mel)
        n_res_per_up = len(self.resblocks) // self.num_upsamples

        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = up(x)
            xs = torch.zeros_like(x)
            for j in range(n_res_per_up):
                xs += self.resblocks[i * n_res_per_up + j](x)
            x = xs / n_res_per_up

        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x

    def generate(self, mel: torch.Tensor) -> torch.Tensor:
        """Generate waveform (inference interface)."""
        return self.forward(mel)

    def remove_weight_norm(self) -> None:
        for up in self.ups:
            nn.utils.parametrize.remove_parametrizations(up, "weight")
        for block in self.resblocks:
            block.remove_weight_norm()
