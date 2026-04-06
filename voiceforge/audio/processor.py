"""Audio processing: normalization, trimming, resampling."""

from __future__ import annotations

from typing import Optional

import torch
import torchaudio.functional as F
from omegaconf import DictConfig


class AudioProcessor:
    """Unified audio preprocessing pipeline.

    Args:
        config: Audio config section from base.yaml.
    """

    def __init__(self, config: DictConfig) -> None:
        self.sample_rate: int = config.get("sample_rate", 22050)
        self.max_wav_value: float = config.get("max_wav_value", 32768.0)

    def load(self, path: str, target_sr: Optional[int] = None) -> torch.Tensor:
        """Load and preprocess audio file.

        Returns:
            Tensor of shape [1, T], float32, normalized.
        """
        from voiceforge.audio.io import load_wav_torch

        sr = target_sr or self.sample_rate
        wav, _ = load_wav_torch(path, sr=sr)
        return wav

    def normalize(self, wav: torch.Tensor) -> torch.Tensor:
        """Peak normalization to [-1, 1]."""
        peak = wav.abs().max()
        if peak > 0:
            wav = wav / peak
        return wav

    def trim_silence(
        self,
        wav: torch.Tensor,
        top_db: float = 30.0,
        frame_length: int = 2048,
        hop_length: int = 512,
    ) -> torch.Tensor:
        """Trim leading and trailing silence based on energy threshold.

        Args:
            wav: Input waveform [1, T] or [T].
            top_db: Threshold in dB below peak.
            frame_length: Analysis frame length.
            hop_length: Hop between frames.

        Returns:
            Trimmed waveform.
        """
        squeeze = False
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
            squeeze = True

        signal = wav.squeeze(0)
        # Compute frame-level energy
        n_frames = 1 + (signal.shape[0] - frame_length) // hop_length
        if n_frames <= 0:
            return wav.squeeze(0) if squeeze else wav

        frames = signal.unfold(0, frame_length, hop_length)
        energy = frames.pow(2).mean(dim=1)
        energy_db = 10 * torch.log10(energy.clamp(min=1e-10))

        threshold = energy_db.max() - top_db

        active = (energy_db >= threshold).nonzero(as_tuple=True)[0]
        if len(active) == 0:
            return wav.squeeze(0) if squeeze else wav

        start_frame = active[0].item()
        end_frame = active[-1].item()

        start_sample = start_frame * hop_length
        end_sample = min(end_frame * hop_length + frame_length, signal.shape[0])

        trimmed = signal[start_sample:end_sample].unsqueeze(0)
        return trimmed.squeeze(0) if squeeze else trimmed

    def resample(
        self, wav: torch.Tensor, orig_sr: int, target_sr: Optional[int] = None,
    ) -> torch.Tensor:
        """Resample audio."""
        target_sr = target_sr or self.sample_rate
        if orig_sr == target_sr:
            return wav
        return F.resample(wav, orig_sr, target_sr)

    def to_mono(self, wav: torch.Tensor) -> torch.Tensor:
        """Convert multi-channel to mono by averaging."""
        if wav.dim() == 2 and wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        return wav
