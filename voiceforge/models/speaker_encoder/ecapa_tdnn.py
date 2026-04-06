"""ECAPA-TDNN Speaker Encoder.

Reference: "ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation
in TDNN Based Speaker Verification" (Desplanques et al., 2020)

State-of-the-art speaker encoder with SE-Res2Block, multi-layer feature
aggregation, and attentive statistical pooling.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from voiceforge.config.registry import ENCODER_REGISTRY


class SEModule(nn.Module):
    """Squeeze-and-Excitation module."""

    def __init__(self, channels: int, se_channels: int = 128) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, se_channels),
            nn.ReLU(inplace=True),
            nn.Linear(se_channels, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        scale = self.fc(x).unsqueeze(-1)  # [B, C, 1]
        return x * scale


class Res2Block(nn.Module):
    """Res2Net-style block with multi-scale feature extraction."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        scale: int = 8,
    ) -> None:
        super().__init__()
        self.scale = scale
        width = channels // scale

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(scale - 1):
            self.convs.append(
                nn.Conv1d(
                    width, width, kernel_size,
                    padding=(kernel_size - 1) // 2 * dilation,
                    dilation=dilation,
                )
            )
            self.bns.append(nn.BatchNorm1d(width))

        self.width = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        chunks = x.split(self.width, dim=1)
        outputs = [chunks[0]]

        for i in range(self.scale - 1):
            if i == 0:
                inp = chunks[i + 1]
            else:
                inp = chunks[i + 1] + outputs[-1]
            outputs.append(F.relu(self.bns[i](self.convs[i](inp))))

        return torch.cat(outputs, dim=1)


class SERes2Block(nn.Module):
    """SE-Res2Block used in ECAPA-TDNN."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        scale: int = 8,
        se_channels: int = 128,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, 1),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            Res2Block(channels, kernel_size, dilation, scale),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, 1),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        self.se = SEModule(channels, se_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.block(x)
        x = self.se(x)
        return x + residual


class AttentiveStatisticsPooling(nn.Module):
    """Attentive statistics pooling layer.

    Computes weighted mean and standard deviation across time.
    """

    def __init__(self, channels: int, attention_channels: int = 128) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(channels * 3, attention_channels, 1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(attention_channels),
            nn.Conv1d(attention_channels, channels, 1),
            nn.Softmax(dim=-1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, T]
        Returns:
            [B, C*2] concatenated weighted mean and std.
        """
        # Compute global statistics for context
        mean = x.mean(dim=-1, keepdim=True).expand_as(x)
        std = x.std(dim=-1, keepdim=True).expand_as(x)
        context = torch.cat([x, mean, std], dim=1)  # [B, 3C, T]

        attn = self.attention(context)  # [B, C, T]

        weighted_mean = (x * attn).sum(dim=-1)  # [B, C]
        weighted_std = torch.sqrt(
            ((x ** 2) * attn).sum(dim=-1) - weighted_mean ** 2 + 1e-8
        )

        return torch.cat([weighted_mean, weighted_std], dim=1)  # [B, 2C]


@ENCODER_REGISTRY.register("ecapa_tdnn")
class ECAPATDNN(nn.Module):
    """ECAPA-TDNN speaker encoder.

    Args:
        n_mels: Input feature dimension.
        channels: Hidden channel dimension (C=1024 in paper).
        embedding_dim: Output embedding dimension.
        n_blocks: Number of SE-Res2Blocks.
        dilation_sizes: Dilation for each block.
        scale: Res2Net scale factor.
        se_channels: SE module bottleneck channels.
    """

    def __init__(
        self,
        n_mels: int = 80,
        channels: int = 1024,
        embedding_dim: int = 192,
        n_blocks: int = 3,
        dilation_sizes: list[int] | None = None,
        scale: int = 8,
        se_channels: int = 128,
    ) -> None:
        super().__init__()

        if dilation_sizes is None:
            dilation_sizes = [2, 3, 4]

        # Initial conv
        self.conv1 = nn.Sequential(
            nn.Conv1d(n_mels, channels, 5, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )

        # SE-Res2Blocks
        self.blocks = nn.ModuleList()
        for d in dilation_sizes[:n_blocks]:
            self.blocks.append(SERes2Block(
                channels, kernel_size=3, dilation=d,
                scale=scale, se_channels=se_channels,
            ))

        # Multi-layer feature aggregation
        self.mfa_conv = nn.Conv1d(channels * n_blocks, channels, 1)
        self.mfa_bn = nn.BatchNorm1d(channels)

        # Attentive statistics pooling
        self.asp = AttentiveStatisticsPooling(channels)

        # Final embedding
        self.fc = nn.Sequential(
            nn.Linear(channels * 2, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Extract speaker embedding.

        Args:
            mel: [B, n_mels, T] mel spectrogram.

        Returns:
            L2-normalized embedding [B, embedding_dim].
        """
        x = self.conv1(mel)  # [B, C, T]

        # Collect block outputs for MFA
        block_outputs = []
        for block in self.blocks:
            x = block(x)
            block_outputs.append(x)

        # Multi-layer Feature Aggregation
        x = torch.cat(block_outputs, dim=1)  # [B, C*n_blocks, T]
        x = F.relu(self.mfa_bn(self.mfa_conv(x)))  # [B, C, T]

        # Attentive Statistical Pooling
        x = self.asp(x)  # [B, C*2]

        # Final projection
        x = self.fc(x)  # [B, embedding_dim]

        # L2 normalize
        x = F.normalize(x, p=2, dim=-1)
        return x

    def encode(self, mel: torch.Tensor) -> torch.Tensor:
        """Alias for forward, used in inference."""
        return self.forward(mel)
