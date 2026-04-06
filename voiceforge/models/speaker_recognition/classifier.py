"""Speaker classification head for training speaker recognition."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from voiceforge.config.registry import MODEL_REGISTRY
from voiceforge.models.speaker_recognition.losses import AAMSoftmax


@MODEL_REGISTRY.register("speaker_classifier")
class SpeakerClassifier(nn.Module):
    """Speaker classifier: encoder + AAM-Softmax head.

    Wraps a speaker encoder (ECAPA-TDNN / GE2E / ResNetSE34) with a
    classification loss head for closed-set speaker recognition training.

    Args:
        encoder_name: Registered encoder name.
        n_classes: Number of speakers.
        embedding_dim: Encoder output dimension.
        margin: AAM-Softmax margin.
        scale: AAM-Softmax scale.
        encoder_kwargs: Additional encoder arguments.
    """

    def __init__(
        self,
        encoder_name: str = "ecapa_tdnn",
        n_classes: int = 7000,
        embedding_dim: int = 192,
        margin: float = 0.2,
        scale: float = 30.0,
        **encoder_kwargs,
    ) -> None:
        super().__init__()
        from voiceforge.config.registry import ENCODER_REGISTRY

        self.encoder = ENCODER_REGISTRY.build(
            encoder_name, embedding_dim=embedding_dim, **encoder_kwargs
        )
        self.loss_fn = AAMSoftmax(
            n_classes=n_classes,
            embedding_dim=embedding_dim,
            margin=margin,
            scale=scale,
        )

    def forward(
        self,
        mel: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            mel: [B, n_mels, T] input mel spectrogram.
            labels: [B] speaker labels (required for training).

        Returns:
            Dict with 'embedding', and optionally 'loss' and 'accuracy'.
        """
        embedding = self.encoder(mel)  # [B, D]

        result = {"embedding": embedding}

        if labels is not None:
            loss, accuracy = self.loss_fn(embedding, labels)
            result["loss"] = loss
            result["accuracy"] = accuracy

        return result
