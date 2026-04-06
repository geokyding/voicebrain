"""Speaker recognition losses: AAM-Softmax, Sub-center ArcFace."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from voiceforge.config.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register("aam_softmax")
class AAMSoftmax(nn.Module):
    """Additive Angular Margin Softmax (ArcFace) loss.

    Commonly used for speaker recognition training.

    Args:
        n_classes: Number of speakers/classes.
        embedding_dim: Input embedding dimension.
        margin: Angular margin in radians.
        scale: Scaling factor.
    """

    def __init__(
        self,
        n_classes: int,
        embedding_dim: int = 192,
        margin: float = 0.2,
        scale: float = 30.0,
    ) -> None:
        super().__init__()
        self.margin = margin
        self.scale = scale
        self.weight = nn.Parameter(torch.FloatTensor(n_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(
        self, embeddings: torch.Tensor, labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            embeddings: [B, D] L2-normalized speaker embeddings.
            labels: [B] class labels.

        Returns:
            Tuple of (loss, accuracy).
        """
        # Normalize weight
        weight_norm = F.normalize(self.weight, dim=-1)

        # Cosine similarity
        cosine = F.linear(embeddings, weight_norm)  # [B, n_classes]

        # ArcFace margin
        sine = torch.sqrt(1.0 - cosine.pow(2).clamp(0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m  # cos(theta + m)

        # Numerical stability
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # One-hot encoding
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)

        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale

        loss = F.cross_entropy(logits, labels)

        # Accuracy
        with torch.no_grad():
            predictions = logits.argmax(dim=-1)
            accuracy = (predictions == labels).float().mean()

        return loss, accuracy


@LOSS_REGISTRY.register("subcenter_arcface")
class SubCenterArcFace(nn.Module):
    """Sub-center ArcFace loss for noisy speaker recognition.

    Uses K sub-centers per class to handle intra-class variation.

    Args:
        n_classes: Number of speakers.
        embedding_dim: Embedding dimension.
        margin: Angular margin.
        scale: Scale factor.
        k: Number of sub-centers.
    """

    def __init__(
        self,
        n_classes: int,
        embedding_dim: int = 192,
        margin: float = 0.2,
        scale: float = 30.0,
        k: int = 3,
    ) -> None:
        super().__init__()
        self.k = k
        self.margin = margin
        self.scale = scale
        self.weight = nn.Parameter(torch.FloatTensor(n_classes * k, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.n_classes = n_classes

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(
        self, embeddings: torch.Tensor, labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight_norm = F.normalize(self.weight, dim=-1)
        cosine = F.linear(embeddings, weight_norm)  # [B, n_classes * k]

        # Reshape to [B, n_classes, k] and take max sub-center
        cosine = cosine.view(-1, self.n_classes, self.k)
        cosine, _ = cosine.max(dim=-1)  # [B, n_classes]

        sine = torch.sqrt(1.0 - cosine.pow(2).clamp(0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m

        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)

        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale
        loss = F.cross_entropy(logits, labels)

        with torch.no_grad():
            accuracy = (logits.argmax(dim=-1) == labels).float().mean()

        return loss, accuracy
