"""Speaker dataset for speaker encoder and speaker recognition training."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import torch

from voiceforge.audio.features import FeatureExtractor
from voiceforge.audio.io import load_wav_torch
from voiceforge.data.dataset import BaseAudioDataset


class SpeakerDataset(BaseAudioDataset):
    """Dataset for speaker encoder / recognition training.

    Returns fixed-length mel segments for each utterance.

    Returns dict with:
        - mel: [n_mels, T] float Tensor (fixed-length random crop)
        - speaker_id: int
    """

    def __init__(
        self,
        filelist_path: str | Path,
        sample_rate: int = 22050,
        n_mels: int = 80,
        num_frames: int = 300,
        data_root: Optional[str | Path] = None,
        audio_config: Optional[dict] = None,
    ) -> None:
        super().__init__(filelist_path, data_root)
        self.sample_rate = sample_rate
        self.num_frames = num_frames

        from omegaconf import OmegaConf

        if audio_config is None:
            audio_config = {
                "sample_rate": sample_rate,
                "n_mels": n_mels,
                "n_fft": 1024,
                "hop_length": 256,
                "win_length": 1024,
                "fmin": 0,
                "fmax": 8000,
            }
        self.feature_extractor = FeatureExtractor(OmegaConf.create(audio_config))

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        audio_path = str(self._resolve_path(item["audio_path"]))

        wav, _ = load_wav_torch(audio_path, sr=self.sample_rate)
        wav = wav.squeeze(0)  # [T]

        mel = self.feature_extractor.mel_spectrogram(wav)  # [n_mels, T]

        # Random crop to fixed length
        if mel.shape[1] > self.num_frames:
            start = random.randint(0, mel.shape[1] - self.num_frames)
            mel = mel[:, start: start + self.num_frames]
        elif mel.shape[1] < self.num_frames:
            # Pad with zeros
            pad_size = self.num_frames - mel.shape[1]
            mel = torch.nn.functional.pad(mel, (0, pad_size))

        return {
            "mel": mel,
            "speaker_id": int(item.get("speaker_id", 0)),
        }
