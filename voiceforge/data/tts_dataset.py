"""TTS dataset: loads text + audio + speaker info for TTS training."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from voiceforge.audio.io import load_wav_torch
from voiceforge.data.dataset import BaseAudioDataset
from voiceforge.text.frontend import TextFrontend


class TTSDataset(BaseAudioDataset):
    """Dataset for TTS training (VITS / FastSpeech2).

    Returns dict with:
        - phoneme_ids: [L] LongTensor
        - wav: [1, T] float Tensor (for VITS end-to-end)
        - mel: [n_mels, T'] float Tensor (optional, for FastSpeech2)
        - speaker_id: int
        - speaker_embed: [embed_dim] (optional)
    """

    def __init__(
        self,
        filelist_path: str | Path,
        sample_rate: int = 22050,
        max_wav_length: int = 131072,
        language: str = "auto",
        add_blank: bool = True,
        data_root: Optional[str | Path] = None,
        load_mel: bool = False,
    ) -> None:
        super().__init__(filelist_path, data_root)
        self.sample_rate = sample_rate
        self.max_wav_length = max_wav_length
        self.load_mel = load_mel
        self.text_frontend = TextFrontend(language=language, add_blank=add_blank)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        audio_path = str(self._resolve_path(item["audio_path"]))

        # Load audio
        wav, _ = load_wav_torch(audio_path, sr=self.sample_rate)
        # wav: [1, T]

        # Truncate if too long
        if wav.shape[1] > self.max_wav_length:
            start = torch.randint(0, wav.shape[1] - self.max_wav_length, (1,)).item()
            wav = wav[:, start: start + self.max_wav_length]

        # Text -> phoneme IDs
        text = item.get("text", "")
        phoneme_ids = self.text_frontend(text)

        result = {
            "phoneme_ids": phoneme_ids,
            "wav": wav.squeeze(0),  # [T]
            "speaker_id": int(item.get("speaker_id", 0)),
        }

        # Optional: load precomputed mel
        if self.load_mel and "mel_path" in item:
            mel = np.load(str(self._resolve_path(item["mel_path"])))
            result["mel"] = torch.from_numpy(mel).float()

        # Optional: load speaker embedding
        if "speaker_embed_path" in item:
            embed_path = str(self._resolve_path(item["speaker_embed_path"]))
            embed = np.load(embed_path)
            result["speaker_embed"] = torch.from_numpy(embed).float()

        return result
