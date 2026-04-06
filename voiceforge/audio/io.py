"""Audio I/O utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
import torch


def load_wav(
    path: str | Path,
    sr: Optional[int] = None,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """Load audio file and return (waveform, sample_rate).

    Args:
        path: Path to audio file.
        sr: Target sample rate. If None, uses native rate.
        mono: Convert to mono if True.

    Returns:
        Tuple of (waveform as float32 ndarray, sample_rate).
    """
    data, orig_sr = sf.read(str(path), dtype="float32", always_2d=True)
    # data shape: [num_samples, channels]

    if mono and data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
    if mono:
        data = data.squeeze(1)

    if sr is not None and sr != orig_sr:
        import torchaudio.functional as F

        if data.ndim == 1:
            wav_tensor = torch.from_numpy(data).unsqueeze(0)
        else:
            wav_tensor = torch.from_numpy(data.T)
        wav_tensor = F.resample(wav_tensor, orig_sr, sr)
        data = wav_tensor.squeeze(0).numpy() if mono else wav_tensor.numpy().T
        return data, sr

    return data, orig_sr


def save_wav(
    path: str | Path,
    wav: np.ndarray | torch.Tensor,
    sr: int,
) -> None:
    """Save waveform to file.

    Args:
        path: Output file path.
        wav: Waveform array or tensor.
        sr: Sample rate.
    """
    if isinstance(wav, torch.Tensor):
        wav = wav.detach().cpu().numpy()
    if wav.ndim > 1:
        wav = wav.squeeze()
    sf.write(str(path), wav, sr)


def load_wav_torch(
    path: str | Path,
    sr: Optional[int] = None,
) -> Tuple[torch.Tensor, int]:
    """Load audio as a torch tensor [1, T].

    Args:
        path: Path to audio file.
        sr: Target sample rate.

    Returns:
        Tuple of (tensor [1, T], sample_rate).
    """
    import torchaudio

    wav, orig_sr = torchaudio.load(str(path))
    # wav: [channels, samples]

    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    if sr is not None and sr != orig_sr:
        wav = torchaudio.functional.resample(wav, orig_sr, sr)
        return wav, sr

    return wav, orig_sr
