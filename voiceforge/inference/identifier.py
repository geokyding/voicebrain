"""Speaker identification and verification inference."""

from __future__ import annotations

from typing import List, Tuple

import torch

from voiceforge.models.speaker_recognition.verification import SpeakerVerifier
from voiceforge.utils.logging import get_logger

logger = get_logger("identifier")


class SpeakerIdentifier:
    """Speaker identification and verification engine.

    Args:
        speaker_encoder: Trained speaker encoder model.
        device: Torch device.
        threshold: Verification similarity threshold.
    """

    def __init__(
        self,
        speaker_encoder: torch.nn.Module,
        device: str = "cuda",
        threshold: float = 0.7,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.encoder = speaker_encoder.to(self.device).eval()
        self.verifier = SpeakerVerifier(threshold=threshold)

    @torch.no_grad()
    def encode(self, audio_path: str) -> torch.Tensor:
        """Extract speaker embedding from audio file.

        Returns:
            [D] speaker embedding tensor.
        """
        mel = self._audio_to_mel(audio_path)
        embedding = self.encoder.encode(mel)
        return embedding.squeeze(0).cpu()

    @torch.no_grad()
    def verify(self, audio1: str, audio2: str) -> Tuple[bool, float]:
        """Verify if two audio files are from the same speaker.

        Returns:
            Tuple of (is_same_speaker, similarity_score).
        """
        emb1 = self.encode(audio1)
        emb2 = self.encode(audio2)
        return self.verifier.verify(emb1, emb2)

    @torch.no_grad()
    def identify(
        self,
        audio: str,
        top_k: int = 1,
    ) -> List[Tuple[str, float]]:
        """Identify speaker from enrolled set.

        Returns:
            List of (speaker_name, similarity) tuples.
        """
        embedding = self.encode(audio)
        return self.verifier.identify(embedding, top_k=top_k)

    def enroll(self, name: str, audio_paths: List[str]) -> torch.Tensor:
        """Enroll a speaker from multiple audio files.

        Returns:
            Averaged speaker embedding [D].
        """
        embeddings = [self.encode(path) for path in audio_paths]
        avg = self.verifier.enroll(name, embeddings)
        logger.info(f"Enrolled speaker '{name}' from {len(audio_paths)} audio files")
        return avg

    def _audio_to_mel(self, audio_path: str) -> torch.Tensor:
        """Load audio and convert to mel spectrogram."""
        from omegaconf import OmegaConf

        from voiceforge.audio.features import FeatureExtractor
        from voiceforge.audio.io import load_wav_torch

        wav, _ = load_wav_torch(audio_path, sr=22050)
        wav = wav.squeeze(0)

        config = OmegaConf.create({
            "sample_rate": 22050, "n_mels": 80, "n_fft": 1024,
            "hop_length": 256, "win_length": 1024, "fmin": 0, "fmax": 8000,
        })
        extractor = FeatureExtractor(config)
        mel = extractor.mel_spectrogram(wav)  # [n_mels, T]
        return mel.unsqueeze(0).to(self.device)  # [1, n_mels, T]
