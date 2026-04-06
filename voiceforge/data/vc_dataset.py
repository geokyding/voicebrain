"""Voice conversion dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from voiceforge.audio.io import load_wav_torch
from voiceforge.data.dataset import BaseAudioDataset


class VCDataset(BaseAudioDataset):
    """Dataset for voice conversion training.

    Filelist format:
        source_audio_path|target_speaker_embed_path|speaker_id

    Returns dict with:
        - src_wav: [T] source waveform
        - src_mel: [n_mels, T'] source mel spectrogram
        - tgt_speaker_embed: [embed_dim] target speaker embedding
        - speaker_id: int
    """

    def __init__(
        self,
        filelist_path: str | Path,
        sample_rate: int = 22050,
        segment_len: int = 128,
        data_root: Optional[str | Path] = None,
        audio_config: Optional[dict] = None,
    ) -> None:
        super().__init__(filelist_path, data_root)
        self.sample_rate = sample_rate
        self.segment_len = segment_len

        from omegaconf import OmegaConf

        if audio_config is None:
            audio_config = {
                "sample_rate": sample_rate,
                "n_mels": 80,
                "n_fft": 1024,
                "hop_length": 256,
                "win_length": 1024,
                "fmin": 0,
                "fmax": 8000,
            }
        from voiceforge.audio.features import FeatureExtractor

        self.feature_extractor = FeatureExtractor(OmegaConf.create(audio_config))

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        audio_path = str(self._resolve_path(item["audio_path"]))

        wav, _ = load_wav_torch(audio_path, sr=self.sample_rate)
        wav = wav.squeeze(0)  # [T]

        mel = self.feature_extractor.mel_spectrogram(wav)  # [n_mels, T]

        # Random crop mel to fixed segment length
        if mel.shape[1] > self.segment_len:
            start = torch.randint(0, mel.shape[1] - self.segment_len, (1,)).item()
            mel = mel[:, start: start + self.segment_len]
        elif mel.shape[1] < self.segment_len:
            pad_size = self.segment_len - mel.shape[1]
            mel = torch.nn.functional.pad(mel, (0, pad_size))

        result = {
            "src_wav": wav,
            "src_mel": mel,
            "speaker_id": int(item.get("speaker_id", 0)),
        }

        # Load target speaker embedding
        if "speaker_embed_path" in item:
            embed = np.load(str(self._resolve_path(item["speaker_embed_path"])))
            result["tgt_speaker_embed"] = torch.from_numpy(embed).float()

        return result
