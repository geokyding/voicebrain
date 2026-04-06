"""Evaluation metrics for speech tasks."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute cosine similarity between two embedding vectors.

    Args:
        a: [D] or [B, D]
        b: [D] or [B, D]

    Returns:
        Similarity score(s) in [-1, 1].
    """
    if a.dim() == 1:
        a = a.unsqueeze(0)
    if b.dim() == 1:
        b = b.unsqueeze(0)
    a = torch.nn.functional.normalize(a, dim=-1)
    b = torch.nn.functional.normalize(b, dim=-1)
    return (a * b).sum(dim=-1)


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Compute Equal Error Rate (EER) for speaker verification.

    Args:
        scores: Similarity scores array.
        labels: Binary labels (1=same speaker, 0=different).

    Returns:
        Tuple of (EER, threshold at EER).
    """
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr

    # Find intersection of FPR and FNR
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2
    threshold = thresholds[idx]

    return float(eer), float(threshold)


def compute_accuracy(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """Compute classification accuracy.

    Args:
        predictions: [B, C] logits or [B] predicted classes.
        targets: [B] ground truth classes.

    Returns:
        Accuracy as float in [0, 1].
    """
    if predictions.dim() == 2:
        predictions = predictions.argmax(dim=-1)
    correct = (predictions == targets).sum().item()
    total = targets.shape[0]
    return correct / total if total > 0 else 0.0


def compute_mel_cepstral_distortion(
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> float:
    """Compute Mel Cepstral Distortion (MCD) between two mel spectrograms.

    Args:
        predicted: [n_mels, T] predicted mel.
        target: [n_mels, T] reference mel.

    Returns:
        MCD value in dB (lower is better).
    """
    # Align lengths
    min_len = min(predicted.shape[-1], target.shape[-1])
    predicted = predicted[..., :min_len]
    target = target[..., :min_len]

    diff = predicted - target
    mcd = torch.sqrt((diff ** 2).sum(dim=0)).mean()
    return float(mcd) * (10.0 / np.log(10)) * np.sqrt(2)
