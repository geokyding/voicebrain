"""Speaker verification: compare embeddings for identity verification."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F


class SpeakerVerifier:
    """Speaker verification engine using cosine similarity.

    Compares speaker embeddings to determine if two utterances
    are from the same speaker, or to identify a speaker from
    a set of enrolled speakers.
    """

    def __init__(self, threshold: float = 0.7) -> None:
        self.threshold = threshold
        self.enrolled_speakers: Dict[str, torch.Tensor] = {}

    def enroll(self, name: str, embeddings: List[torch.Tensor]) -> torch.Tensor:
        """Enroll a speaker by averaging multiple embeddings.

        Args:
            name: Speaker name/ID.
            embeddings: List of [D] embedding tensors.

        Returns:
            Averaged and normalized embedding [D].
        """
        stacked = torch.stack(embeddings)
        avg_embedding = stacked.mean(dim=0)
        avg_embedding = F.normalize(avg_embedding, p=2, dim=-1)
        self.enrolled_speakers[name] = avg_embedding
        return avg_embedding

    def verify(
        self,
        embedding1: torch.Tensor,
        embedding2: torch.Tensor,
    ) -> Tuple[bool, float]:
        """Verify if two embeddings are from the same speaker.

        Args:
            embedding1: [D] first speaker embedding.
            embedding2: [D] second speaker embedding.

        Returns:
            Tuple of (is_same_speaker, similarity_score).
        """
        e1 = F.normalize(embedding1, p=2, dim=-1)
        e2 = F.normalize(embedding2, p=2, dim=-1)
        similarity = torch.dot(e1, e2).item()
        return similarity >= self.threshold, similarity

    def identify(
        self,
        embedding: torch.Tensor,
        top_k: int = 1,
    ) -> List[Tuple[str, float]]:
        """Identify speaker from enrolled set.

        Args:
            embedding: [D] query embedding.
            top_k: Return top-k matches.

        Returns:
            List of (speaker_name, similarity) tuples, sorted by similarity.
        """
        if not self.enrolled_speakers:
            return []

        embedding = F.normalize(embedding, p=2, dim=-1)

        scores: List[Tuple[str, float]] = []
        for name, enrolled_emb in self.enrolled_speakers.items():
            sim = torch.dot(embedding, enrolled_emb).item()
            scores.append((name, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def set_threshold(self, threshold: float) -> None:
        """Update verification threshold."""
        self.threshold = threshold
