"""TTS Synthesizer: text -> waveform inference."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from voiceforge.utils.logging import get_logger

logger = get_logger("synthesizer")


class Synthesizer:
    """TTS inference engine.

    Handles text-to-speech synthesis with optional voice cloning.

    Args:
        tts_model: Trained TTS model (VITS or FastSpeech2).
        speaker_encoder: Speaker encoder for voice cloning.
        vocoder: Optional standalone vocoder (for FastSpeech2).
        device: Torch device.
        language: Default language for text frontend.
    """

    def __init__(
        self,
        tts_model: torch.nn.Module,
        speaker_encoder: Optional[torch.nn.Module] = None,
        vocoder: Optional[torch.nn.Module] = None,
        device: str = "cuda",
        language: str = "auto",
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.tts_model = tts_model.to(self.device).eval()
        self.speaker_encoder = speaker_encoder
        if speaker_encoder is not None:
            self.speaker_encoder = speaker_encoder.to(self.device).eval()
        self.vocoder = vocoder
        if vocoder is not None:
            self.vocoder = vocoder.to(self.device).eval()

        from voiceforge.text.frontend import TextFrontend

        self.text_frontend = TextFrontend(language=language)

    @torch.no_grad()
    def synthesize(
        self,
        text: str,
        speaker: Optional[str | torch.Tensor | np.ndarray] = None,
        speed: float = 1.0,
        noise_scale: float = 0.667,
    ) -> np.ndarray:
        """Synthesize speech from text.

        Args:
            text: Input text (Chinese/English/mixed).
            speaker: Speaker reference - can be:
                - Path to reference audio file
                - Pre-computed speaker embedding tensor
                - None for default speaker
            speed: Speech speed factor (>1 = slower).
            noise_scale: Sampling noise scale.

        Returns:
            Waveform as numpy array [T].
        """
        # Text to phoneme IDs
        phoneme_ids = self.text_frontend(text)
        phoneme_ids = phoneme_ids.unsqueeze(0).to(self.device)
        text_lengths = torch.LongTensor([phoneme_ids.shape[1]]).to(self.device)

        # Get speaker embedding
        speaker_embed = self._get_speaker_embedding(speaker)

        # Generate
        wav = self.tts_model.infer(
            phoneme_ids, text_lengths,
            speaker_embed=speaker_embed,
            length_scale=speed,
            noise_scale=noise_scale,
        )

        # If model outputs mel (FastSpeech2), use vocoder
        if self.vocoder is not None and wav.shape[1] != 1:
            wav = self.vocoder.generate(wav)

        wav = wav.squeeze().cpu().numpy()
        # Normalize
        wav = wav / max(abs(wav.max()), abs(wav.min()), 1e-8)
        return wav

    def _get_speaker_embedding(
        self, speaker: Optional[str | torch.Tensor | np.ndarray],
    ) -> Optional[torch.Tensor]:
        """Extract or load speaker embedding."""
        if speaker is None:
            return None

        if isinstance(speaker, torch.Tensor):
            spk = speaker.to(self.device)
            return spk.unsqueeze(0) if spk.dim() == 1 else spk

        if isinstance(speaker, np.ndarray):
            return torch.from_numpy(speaker).float().unsqueeze(0).to(self.device)

        if isinstance(speaker, str):
            # Path to reference audio
            return self._encode_speaker_from_audio(speaker)

        return None

    def _encode_speaker_from_audio(self, audio_path: str) -> torch.Tensor:
        """Extract speaker embedding from reference audio."""
        if self.speaker_encoder is None:
            raise ValueError("Speaker encoder required for voice cloning from audio")

        from omegaconf import OmegaConf

        from voiceforge.audio.features import FeatureExtractor
        from voiceforge.audio.io import load_wav_torch

        wav, sr = load_wav_torch(audio_path, sr=22050)
        wav = wav.to(self.device)

        config = OmegaConf.create({
            "sample_rate": 22050, "n_mels": 80, "n_fft": 1024,
            "hop_length": 256, "win_length": 1024, "fmin": 0, "fmax": 8000,
        })
        extractor = FeatureExtractor(config)
        mel = extractor.mel_spectrogram(wav.squeeze(0)).unsqueeze(0).to(self.device)

        embedding = self.speaker_encoder.encode(mel)
        return embedding
