"""ResNetSE34 Speaker Encoder.

Lightweight ResNet-based speaker encoder with Squeeze-and-Excitation blocks.
Alternative to ECAPA-TDNN for speaker embedding extraction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from voiceforge.config.registry import ENCODER_REGISTRY


class SEBasicBlock(nn.Module):
    """Basic residual block with Squeeze-and-Excitation."""

    expansion = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        se_reduction: int = 8,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # SE module
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_channels, out_channels // se_reduction),
            nn.ReLU(inplace=True),
            nn.Linear(out_channels // se_reduction, out_channels),
            nn.Sigmoid(),
        )

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        se_weight = self.se(out).unsqueeze(-1).unsqueeze(-1)
        out = out * se_weight
        out += self.shortcut(x)
        return F.relu(out)


@ENCODER_REGISTRY.register("resnet_se34")
class ResNetSE34(nn.Module):
    """ResNet-SE34 speaker encoder.

    2D ResNet operating on mel spectrograms treated as single-channel images.

    Args:
        n_mels: Number of mel channels.
        embedding_dim: Output embedding dimension.
        layers: Number of blocks per stage.
    """

    def __init__(
        self,
        n_mels: int = 80,
        embedding_dim: int = 256,
        layers: list[int] | None = None,
    ) -> None:
        super().__init__()
        if layers is None:
            layers = [3, 4, 6, 3]

        self.in_channels = 64

        self.conv1 = nn.Conv2d(1, 64, 7, stride=(2, 1), padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, layers[0])
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)

        # Pooling + projection
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, embedding_dim)
        self.bn_fc = nn.BatchNorm1d(embedding_dim)

    def _make_layer(self, out_channels: int, num_blocks: int, stride: int = 1) -> nn.Sequential:
        layers = [SEBasicBlock(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels
        for _ in range(1, num_blocks):
            layers.append(SEBasicBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Extract speaker embedding.

        Args:
            mel: [B, n_mels, T] mel spectrogram.

        Returns:
            L2-normalized embedding [B, embedding_dim].
        """
        # Reshape to [B, 1, n_mels, T] for 2D conv
        x = mel.unsqueeze(1)

        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.pool(x).flatten(1)  # [B, 512]
        x = self.bn_fc(self.fc(x))  # [B, embedding_dim]
        x = F.normalize(x, p=2, dim=-1)
        return x

    def encode(self, mel: torch.Tensor) -> torch.Tensor:
        return self.forward(mel)
