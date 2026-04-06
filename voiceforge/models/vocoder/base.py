"""Abstract base class for vocoders."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseVocoder(nn.Module, ABC):
    """Abstract vocoder interface.

    All vocoder implementations must provide a `generate` method
    that converts mel spectrograms to waveforms.
    """

    @abstractmethod
    def generate(self, mel: torch.Tensor) -> torch.Tensor:
        """Generate waveform from mel spectrogram.

        Args:
            mel: [B, n_mels, T] mel spectrogram.

        Returns:
            [B, 1, T_wav] waveform.
        """
        ...

    def remove_weight_norm(self) -> None:
        """Remove weight normalization for inference speedup."""
        pass
