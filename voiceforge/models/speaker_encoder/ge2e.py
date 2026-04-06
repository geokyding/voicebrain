"""GE2E (Generalized End-to-End) Speaker Encoder.

Reference: "Generalized End-to-End Loss for Speaker Verification"
(Wan et al., 2018, https://arxiv.org/abs/1710.10467)

Architecture: 3-layer LSTM + linear projection -> L2-normalized embedding.
Trained with GE2E loss for speaker discrimination.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from voiceforge.config.registry import ENCODER_REGISTRY


@ENCODER_REGISTRY.register("ge2e")
class GE2ESpeakerEncoder(nn.Module):
    """GE2E Speaker Encoder.

    Takes mel-spectrogram frames and produces a fixed-size speaker embedding.

    Args:
        n_mels: Number of mel channels (input feature dimension).
        hidden_dim: LSTM hidden dimension.
        embedding_dim: Output embedding dimension.
        num_layers: Number of LSTM layers.
    """

    def __init__(
        self,
        n_mels: int = 80,
        hidden_dim: int = 256,
        embedding_dim: int = 256,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_mels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.projection = nn.Linear(hidden_dim, embedding_dim)

        # GE2E learnable parameters
        self.similarity_weight = nn.Parameter(torch.tensor(10.0))
        self.similarity_bias = nn.Parameter(torch.tensor(-5.0))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Extract speaker embedding from mel spectrogram.

        Args:
            mel: [B, n_mels, T] mel spectrogram.

        Returns:
            L2-normalized embedding [B, embedding_dim].
        """
        # Transpose to [B, T, n_mels] for LSTM
        x = mel.transpose(1, 2)

        # LSTM forward
        self.lstm.flatten_parameters()
        output, _ = self.lstm(x)  # [B, T, hidden_dim]

        # Take the last frame's hidden state
        embedding = self.projection(output[:, -1, :])  # [B, embedding_dim]

        # L2 normalize
        embedding = F.normalize(embedding, p=2, dim=-1)
        return embedding

    def encode(self, mel: torch.Tensor) -> torch.Tensor:
        """Alias for forward, used in inference pipeline."""
        return self.forward(mel)


class GE2ELoss(nn.Module):
    """Generalized End-to-End loss for speaker verification.

    Computes similarity matrix between embeddings within a batch
    structured as N speakers x M utterances, then applies softmax
    or contrast loss.

    Args:
        loss_type: "softmax" or "contrast".
    """

    def __init__(self, loss_type: str = "softmax") -> None:
        super().__init__()
        self.loss_type = loss_type

    def forward(
        self,
        embeddings: torch.Tensor,
        num_speakers: int,
        num_utts: int,
    ) -> torch.Tensor:
        """Compute GE2E loss.

        Args:
            embeddings: [N*M, D] L2-normalized embeddings.
            num_speakers: N (number of speakers in batch).
            num_utts: M (number of utterances per speaker).

        Returns:
            Scalar loss.
        """
        # Reshape to [N, M, D]
        embeddings = embeddings.view(num_speakers, num_utts, -1)

        # Compute centroids for each speaker
        # For each utterance, the centroid excludes that utterance
        centroids_excl = []
        for j in range(num_utts):
            mask = torch.ones(num_utts, dtype=torch.bool, device=embeddings.device)
            mask[j] = False
            centroid_j = embeddings[:, mask, :].mean(dim=1)  # [N, D]
            centroid_j = F.normalize(centroid_j, p=2, dim=-1)
            centroids_excl.append(centroid_j)

        # Full centroids (for cross-speaker similarity)
        centroids = F.normalize(embeddings.mean(dim=1), p=2, dim=-1)  # [N, D]

        # Build similarity matrix [N, M, N]
        sim_matrix = torch.zeros(
            num_speakers, num_utts, num_speakers,
            device=embeddings.device,
        )

        for i in range(num_speakers):
            for j in range(num_utts):
                e_ij = embeddings[i, j]  # [D]
                for k in range(num_speakers):
                    if k == i:
                        # Use exclusive centroid
                        sim_matrix[i, j, k] = torch.dot(e_ij, centroids_excl[j][k])
                    else:
                        sim_matrix[i, j, k] = torch.dot(e_ij, centroids[k])

        # Apply softmax loss
        sim_matrix = sim_matrix.view(num_speakers * num_utts, num_speakers)
        targets = torch.arange(num_speakers, device=embeddings.device).repeat_interleave(num_utts)

        loss = F.cross_entropy(sim_matrix, targets)
        return loss
