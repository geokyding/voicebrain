"""VITS HiFi-GAN Decoder: generates waveform from latent representations."""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

LRELU_SLOPE = 0.1


class ResBlock1(nn.Module):
    """HiFi-GAN ResBlock type 1: multi-dilation residual block."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 3, 5),
    ) -> None:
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


class HiFiGANDecoder(nn.Module):
    """HiFi-GAN v1 Generator used as the VITS decoder.

    Upsamples latent representations to waveform via transposed convolutions
    and multi-receptive-field fusion (MRF) blocks.

    Args:
        initial_channel: Input channels (inter_channels from VITS).
        upsample_rates: Upsampling rates for each stage.
        upsample_initial_channel: Channels after first projection.
        upsample_kernel_sizes: Kernel sizes for transposed convs.
        resblock_kernel_sizes: Kernel sizes for MRF blocks.
        resblock_dilation_sizes: Dilation rates for each MRF block.
        gin_channels: Speaker conditioning channels.
    """

    def __init__(
        self,
        initial_channel: int = 192,
        upsample_rates: List[int] | None = None,
        upsample_initial_channel: int = 512,
        upsample_kernel_sizes: List[int] | None = None,
        resblock_kernel_sizes: List[int] | None = None,
        resblock_dilation_sizes: List[List[int]] | None = None,
        gin_channels: int = 0,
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

        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, padding=3)

        # Upsampling layers
        self.ups = nn.ModuleList()
        ch = upsample_initial_channel
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                nn.utils.parametrizations.weight_norm(
                    nn.ConvTranspose1d(
                        ch, ch // 2, k,
                        stride=u,
                        padding=(k - u) // 2,
                    )
                )
            )
            ch = ch // 2

        # MRF (Multi-Receptive Field Fusion) blocks
        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            res_ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(ResBlock1(res_ch, k, tuple(d)))

        self.conv_post = nn.Conv1d(ch, 1, 7, padding=3)

        # Speaker conditioning
        if gin_channels > 0:
            self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)

    def forward(
        self,
        x: torch.Tensor,
        g: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Generate waveform from latent.

        Args:
            x: [B, initial_channel, T] latent representation.
            g: [B, gin_channels, 1] speaker conditioning.

        Returns:
            [B, 1, T*prod(upsample_rates)] waveform.
        """
        x = self.conv_pre(x)

        if g is not None and hasattr(self, "cond"):
            x = x + self.cond(g)

        n_res_per_up = len(self.resblocks) // self.num_upsamples

        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = up(x)

            # Sum MRF block outputs
            xs = torch.zeros_like(x)
            for j in range(n_res_per_up):
                xs += self.resblocks[i * n_res_per_up + j](x)
            x = xs / n_res_per_up

        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x

    def remove_weight_norm(self) -> None:
        for up in self.ups:
            nn.utils.parametrize.remove_parametrizations(up, "weight")
        for block in self.resblocks:
            block.remove_weight_norm()
