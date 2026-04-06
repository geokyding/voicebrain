"""Voice conversion inference engine."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from voiceforge.utils.logging import get_logger

logger = get_logger("converter")


class VoiceConverter:
    """Voice conversion inference engine.

    Converts source audio to target speaker's voice.

    Args:
        vc_model: Trained voice conversion model (VITS-VC or AutoVC).
        speaker_encoder: Speaker encoder for embedding extraction.
        vocoder: Standalone vocoder (needed for AutoVC, not for VITS-VC).
        device: Torch device.
    """

    def __init__(
        self,
        vc_model: torch.nn.Module,
        speaker_encoder: torch.nn.Module,
        vocoder: Optional[torch.nn.Module] = None,
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.vc_model = vc_model.to(self.device).eval()
        self.speaker_encoder = speaker_encoder.to(self.device).eval()
        self.vocoder = vocoder
        if vocoder is not None:
            self.vocoder = vocoder.to(self.device).eval()

    @torch.no_grad()
    def convert(
        self,
        source_audio: str,
        target_speaker: str | torch.Tensor | np.ndarray,
    ) -> np.ndarray:
        """Convert source audio to target speaker's voice.

        Args:
            source_audio: Path to source audio file.
            target_speaker: Target speaker - audio path or embedding.

        Returns:
            Converted waveform as numpy array [T].
        """
        from omegaconf import OmegaConf

        from voiceforge.audio.features import FeatureExtractor
        from voiceforge.audio.io import load_wav_torch

        # Load source audio
        wav, _ = load_wav_torch(source_audio, sr=22050)
        wav = wav.squeeze(0).to(self.device)

        config = OmegaConf.create({
            "sample_rate": 22050, "n_mels": 80, "n_fft": 1024,
            "hop_length": 256, "win_length": 1024, "fmin": 0, "fmax": 8000,
        })
        extractor = FeatureExtractor(config)

        # Extract source features
        spec = extractor.linear_spectrogram(wav).unsqueeze(0).to(self.device)
        spec_lengths = torch.LongTensor([spec.shape[2]]).to(self.device)

        # Source speaker embedding
        mel_src = extractor.mel_spectrogram(wav).unsqueeze(0).to(self.device)
        src_embed = self.speaker_encoder.encode(mel_src).squeeze(0)

        # Target speaker embedding
        tgt_embed = self._get_target_embedding(target_speaker, extractor)

        # Check model type and convert
        if hasattr(self.vc_model, "convert"):
            # VITS-VC or AutoVC with convert method
            if hasattr(self.vc_model, "posterior_encoder"):
                # VITS-VC
                result = self.vc_model.convert(
                    spec, spec_lengths, src_embed.unsqueeze(0), tgt_embed.unsqueeze(0)
                )
            else:
                # AutoVC
                mel_input = extractor.mel_spectrogram(wav).unsqueeze(0).to(self.device)
                result = self.vc_model.convert(
                    mel_input, src_embed.unsqueeze(0), tgt_embed.unsqueeze(0)
                )
                # Need vocoder for mel -> wav
                if self.vocoder is not None:
                    result = self.vocoder.generate(result)
        else:
            raise ValueError("Model does not have a convert method")

        wav_out = result.squeeze().cpu().numpy()
        wav_out = wav_out / max(abs(wav_out.max()), abs(wav_out.min()), 1e-8)
        return wav_out

    def _get_target_embedding(
        self,
        target_speaker: str | torch.Tensor | np.ndarray,
        extractor,
    ) -> torch.Tensor:
        """Get target speaker embedding."""
        if isinstance(target_speaker, torch.Tensor):
            return target_speaker.to(self.device)

        if isinstance(target_speaker, np.ndarray):
            return torch.from_numpy(target_speaker).float().to(self.device)

        # Path to audio
        from voiceforge.audio.io import load_wav_torch

        wav_tgt, _ = load_wav_torch(target_speaker, sr=22050)
        wav_tgt = wav_tgt.squeeze(0).to(self.device)
        mel_tgt = extractor.mel_spectrogram(wav_tgt).unsqueeze(0).to(self.device)
        return self.speaker_encoder.encode(mel_tgt).squeeze(0)
