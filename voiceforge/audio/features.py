"""Acoustic feature extraction: mel-spectrogram, MFCC, pitch, energy."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as torch_f
from omegaconf import DictConfig


class FeatureExtractor:
    """Extract acoustic features from waveforms.

    All parameters are unified from the global audio config to ensure
    consistency across all models (TTS, Speaker, VC, Vocoder).

    Args:
        config: Audio config section from base.yaml.
    """

    def __init__(self, config: DictConfig) -> None:
        self.sample_rate: int = config.get("sample_rate", 22050)
        self.n_fft: int = config.get("n_fft", 1024)
        self.hop_length: int = config.get("hop_length", 256)
        self.win_length: int = config.get("win_length", 1024)
        self.n_mels: int = config.get("n_mels", 80)
        self.fmin: float = config.get("fmin", 0)
        self.fmax: float = config.get("fmax", 8000)

        self._mel_basis: Optional[torch.Tensor] = None
        self._hann_window: dict[str, torch.Tensor] = {}

    def _get_mel_basis(self, device: torch.device) -> torch.Tensor:
        """Lazily compute and cache mel filterbank."""
        if self._mel_basis is None or self._mel_basis.device != device:
            import librosa

            mel_np = librosa.filters.mel(
                sr=self.sample_rate,
                n_fft=self.n_fft,
                n_mels=self.n_mels,
                fmin=self.fmin,
                fmax=self.fmax,
            )
            self._mel_basis = torch.from_numpy(mel_np).float().to(device)
        return self._mel_basis

    def _get_window(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        if key not in self._hann_window:
            self._hann_window[key] = torch.hann_window(self.win_length).to(device)
        return self._hann_window[key]

    def stft(self, wav: torch.Tensor) -> torch.Tensor:
        """Compute STFT magnitude.

        Args:
            wav: [B, T] or [T]

        Returns:
            Magnitude spectrogram [B, n_fft//2+1, frames] or [n_fft//2+1, frames].
        """
        squeeze = False
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
            squeeze = True

        # Pad to ensure full frames
        pad_amount = (self.n_fft - self.hop_length) // 2
        wav = torch_f.pad(wav, (pad_amount, pad_amount), mode="reflect")

        window = self._get_window(wav.device)

        spec = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=False,
            return_complex=True,
        )
        mag = spec.abs()  # [B, n_fft//2+1, T]

        if squeeze:
            mag = mag.squeeze(0)
        return mag

    def mel_spectrogram(self, wav: torch.Tensor) -> torch.Tensor:
        """Compute log mel-spectrogram.

        Args:
            wav: [B, T] or [T], float32 in [-1, 1].

        Returns:
            Log mel-spectrogram [B, n_mels, frames] or [n_mels, frames].
        """
        squeeze = False
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
            squeeze = True

        mag = self.stft(wav)  # [B, freq, T]
        mel_basis = self._get_mel_basis(wav.device)
        mel = torch.matmul(mel_basis, mag)  # [B, n_mels, T]
        log_mel = torch.log(torch.clamp(mel, min=1e-5))

        if squeeze:
            log_mel = log_mel.squeeze(0)
        return log_mel

    def linear_spectrogram(self, wav: torch.Tensor) -> torch.Tensor:
        """Compute log linear spectrogram.

        Args:
            wav: [B, T] or [T].

        Returns:
            Log linear spectrogram.
        """
        mag = self.stft(wav)
        return torch.log(torch.clamp(mag, min=1e-5))

    def energy(self, wav: torch.Tensor) -> torch.Tensor:
        """Compute frame-level energy.

        Args:
            wav: [B, T] or [T].

        Returns:
            Energy [B, frames] or [frames].
        """
        mag = self.stft(wav)
        # RMS energy per frame
        e = torch.norm(mag, dim=-2)  # norm across freq bins
        return e

    def pitch(self, wav: torch.Tensor, method: str = "pyin") -> torch.Tensor:
        """Extract fundamental frequency (F0).

        Args:
            wav: [T] mono waveform (numpy or tensor).
            method: "pyin" or "dio".

        Returns:
            F0 contour [frames].
        """
        import numpy as np

        if isinstance(wav, torch.Tensor):
            wav_np = wav.detach().cpu().numpy()
        else:
            wav_np = wav

        if wav_np.ndim > 1:
            wav_np = wav_np.squeeze()

        if method == "pyin":
            import librosa

            f0, voiced_flag, voiced_prob = librosa.pyin(
                wav_np,
                fmin=librosa.note_to_hz("C2"),
                fmax=librosa.note_to_hz("C7"),
                sr=self.sample_rate,
                hop_length=self.hop_length,
            )
            f0 = np.nan_to_num(f0)
        else:
            raise ValueError(f"Unknown pitch method: {method}")

        return torch.from_numpy(f0).float()

    def mfcc(self, wav: torch.Tensor, n_mfcc: int = 13) -> torch.Tensor:
        """Compute MFCC features.

        Args:
            wav: [T] mono waveform.
            n_mfcc: Number of MFCC coefficients.

        Returns:
            MFCC [n_mfcc, frames].
        """
        from scipy.fftpack import dct

        mel = self.mel_spectrogram(wav)  # [n_mels, T]
        if isinstance(mel, torch.Tensor):
            mel_np = mel.detach().cpu().numpy()
        else:
            mel_np = mel

        mfcc_np = dct(mel_np, type=2, axis=0, norm="ortho")[:n_mfcc]
        return torch.from_numpy(mfcc_np).float()
