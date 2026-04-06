"""Audio data augmentation for training robustness."""

from __future__ import annotations

import random
from typing import Optional

import torch


def add_noise(
    wav: torch.Tensor,
    noise: Optional[torch.Tensor] = None,
    snr_db: float = 20.0,
) -> torch.Tensor:
    """Add noise to waveform at a specified SNR.

    Args:
        wav: Clean waveform [T] or [1, T].
        noise: Noise waveform. If None, uses Gaussian noise.
        snr_db: Signal-to-noise ratio in dB.

    Returns:
        Noisy waveform.
    """
    if noise is None:
        noise = torch.randn_like(wav)

    # Match lengths
    if noise.shape[-1] < wav.shape[-1]:
        repeats = wav.shape[-1] // noise.shape[-1] + 1
        noise = noise.repeat(*([1] * (noise.dim() - 1)), repeats)
    noise = noise[..., : wav.shape[-1]]

    signal_power = wav.pow(2).mean()
    noise_power = noise.pow(2).mean()

    if noise_power == 0:
        return wav

    snr_linear = 10 ** (snr_db / 10)
    scale = torch.sqrt(signal_power / (snr_linear * noise_power))

    return wav + scale * noise


def speed_perturb(
    wav: torch.Tensor,
    sr: int = 22050,
    factor: Optional[float] = None,
) -> torch.Tensor:
    """Apply speed perturbation via resampling.

    Args:
        wav: Waveform [1, T] or [T].
        sr: Sample rate.
        factor: Speed factor. If None, randomly chosen from {0.9, 1.0, 1.1}.

    Returns:
        Speed-modified waveform.
    """
    import torchaudio.functional as F

    if factor is None:
        factor = random.choice([0.9, 1.0, 1.1])

    if factor == 1.0:
        return wav

    new_sr = int(sr * factor)
    return F.resample(wav, new_sr, sr)


def random_gain(wav: torch.Tensor, min_db: float = -6.0, max_db: float = 6.0) -> torch.Tensor:
    """Apply random gain in dB."""
    gain_db = random.uniform(min_db, max_db)
    gain_linear = 10 ** (gain_db / 20)
    return wav * gain_linear


def random_trim(wav: torch.Tensor, max_trim_ratio: float = 0.1) -> torch.Tensor:
    """Randomly trim start/end of waveform."""
    length = wav.shape[-1]
    max_trim = int(length * max_trim_ratio)
    if max_trim <= 0:
        return wav
    start = random.randint(0, max_trim)
    end = length - random.randint(0, max_trim)
    return wav[..., start:end]
