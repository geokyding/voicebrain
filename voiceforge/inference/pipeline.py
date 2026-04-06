"""Unified VoiceForge Pipeline: single API for all tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import torch

from voiceforge.utils.logging import get_logger

logger = get_logger("pipeline")


class VoiceForgePipeline:
    """Unified inference pipeline for TTS, speaker recognition, and voice conversion.

    Provides a simple, consistent API across all voice tasks.

    Example::

        pipeline = VoiceForgePipeline.from_pretrained("./checkpoints/")

        # TTS with voice cloning
        wav = pipeline.synthesize("Hello world", speaker="ref.wav")

        # Speaker verification
        is_same, score = pipeline.verify("audio1.wav", "audio2.wav")

        # Voice conversion
        wav = pipeline.convert("source.wav", target_speaker="target.wav")
    """

    def __init__(
        self,
        tts_model: Optional[torch.nn.Module] = None,
        speaker_encoder: Optional[torch.nn.Module] = None,
        speaker_classifier: Optional[torch.nn.Module] = None,
        vc_model: Optional[torch.nn.Module] = None,
        vocoder: Optional[torch.nn.Module] = None,
        device: str = "auto",
        language: str = "auto",
    ) -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.language = language

        self._synthesizer = None
        self._identifier = None
        self._converter = None

        if tts_model is not None:
            from voiceforge.inference.synthesizer import Synthesizer

            self._synthesizer = Synthesizer(
                tts_model, speaker_encoder, vocoder, device, language
            )

        if speaker_encoder is not None:
            from voiceforge.inference.identifier import SpeakerIdentifier

            self._identifier = SpeakerIdentifier(speaker_encoder, device)

        if vc_model is not None and speaker_encoder is not None:
            from voiceforge.inference.converter import VoiceConverter

            self._converter = VoiceConverter(vc_model, speaker_encoder, vocoder, device)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        device: str = "auto",
        language: str = "auto",
    ) -> "VoiceForgePipeline":
        """Load pipeline from a directory containing pretrained models.

        Expected directory structure::

            model_dir/
                config.json          # Pipeline config
                speaker_encoder.pt   # Speaker encoder weights
                tts_model.pt         # TTS model weights (optional)
                vc_model.pt          # VC model weights (optional)
                vocoder.pt           # Vocoder weights (optional)

        Args:
            model_dir: Directory containing model files.
            device: Target device.
            language: Text frontend language.

        Returns:
            Configured VoiceForgePipeline.
        """
        model_dir = Path(model_dir)

        # Load config
        config_path = model_dir / "config.json"
        config = {}
        if config_path.exists():
            with open(config_path) as f:
                config = json.load(f)

        kwargs = {"device": device, "language": language}

        # Load speaker encoder
        spk_path = model_dir / "speaker_encoder.pt"
        if spk_path.exists():
            encoder_type = config.get("speaker_encoder_type", "ge2e")
            from voiceforge.config.registry import ENCODER_REGISTRY

            encoder = ENCODER_REGISTRY.build(encoder_type)
            from voiceforge.utils.checkpoint import load_model_only

            load_model_only(spk_path, encoder)
            kwargs["speaker_encoder"] = encoder
            logger.info(f"Loaded speaker encoder: {encoder_type}")

        # Load TTS model
        tts_path = model_dir / "tts_model.pt"
        if tts_path.exists():
            tts_type = config.get("tts_type", "vits")
            from voiceforge.config.registry import MODEL_REGISTRY

            tts = MODEL_REGISTRY.build(tts_type)
            from voiceforge.utils.checkpoint import load_model_only

            load_model_only(tts_path, tts)
            kwargs["tts_model"] = tts
            logger.info(f"Loaded TTS model: {tts_type}")

        # Load VC model
        vc_path = model_dir / "vc_model.pt"
        if vc_path.exists():
            vc_type = config.get("vc_type", "vits_vc")
            from voiceforge.config.registry import MODEL_REGISTRY

            vc = MODEL_REGISTRY.build(vc_type)
            from voiceforge.utils.checkpoint import load_model_only

            load_model_only(vc_path, vc)
            kwargs["vc_model"] = vc
            logger.info(f"Loaded VC model: {vc_type}")

        # Load vocoder
        voc_path = model_dir / "vocoder.pt"
        if voc_path.exists():
            from voiceforge.config.registry import VOCODER_REGISTRY

            voc_type = config.get("vocoder_type", "hifigan_v1")
            voc = VOCODER_REGISTRY.build(voc_type)
            from voiceforge.utils.checkpoint import load_model_only

            load_model_only(voc_path, voc)
            kwargs["vocoder"] = voc
            logger.info(f"Loaded vocoder: {voc_type}")

        return cls(**kwargs)

    # ========== TTS ==========

    def synthesize(
        self,
        text: str,
        speaker: Optional[Union[str, torch.Tensor, np.ndarray]] = None,
        speed: float = 1.0,
        output_path: Optional[str] = None,
    ) -> np.ndarray:
        """Synthesize speech from text.

        Args:
            text: Input text.
            speaker: Reference audio path, embedding tensor, or None.
            speed: Speech speed (>1 = slower).
            output_path: Optional path to save output WAV.

        Returns:
            Waveform as numpy array.
        """
        if self._synthesizer is None:
            raise RuntimeError("TTS model not loaded")

        wav = self._synthesizer.synthesize(text, speaker=speaker, speed=speed)

        if output_path is not None:
            from voiceforge.audio.io import save_wav

            save_wav(output_path, wav, 22050)

        return wav

    # ========== Speaker Recognition ==========

    def identify(
        self,
        audio: str,
        top_k: int = 1,
    ) -> List[Tuple[str, float]]:
        """Identify speaker from enrolled set.

        Returns:
            List of (speaker_name, similarity) matches.
        """
        if self._identifier is None:
            raise RuntimeError("Speaker encoder not loaded")
        return self._identifier.identify(audio, top_k=top_k)

    def verify(
        self,
        audio1: str,
        audio2: str,
    ) -> Tuple[bool, float]:
        """Verify if two audio files are from the same speaker.

        Returns:
            (is_same_speaker, similarity_score).
        """
        if self._identifier is None:
            raise RuntimeError("Speaker encoder not loaded")
        return self._identifier.verify(audio1, audio2)

    def enroll_speaker(
        self,
        name: str,
        audio_paths: List[str],
    ) -> torch.Tensor:
        """Enroll a speaker for identification.

        Args:
            name: Speaker name/ID.
            audio_paths: List of reference audio files.

        Returns:
            Averaged speaker embedding.
        """
        if self._identifier is None:
            raise RuntimeError("Speaker encoder not loaded")
        return self._identifier.enroll(name, audio_paths)

    def encode_speaker(self, audio: str) -> torch.Tensor:
        """Extract speaker embedding from audio.

        Returns:
            Speaker embedding tensor [D].
        """
        if self._identifier is None:
            raise RuntimeError("Speaker encoder not loaded")
        return self._identifier.encode(audio)

    # ========== Voice Conversion ==========

    def convert(
        self,
        source_audio: str,
        target_speaker: Union[str, torch.Tensor, np.ndarray],
        output_path: Optional[str] = None,
    ) -> np.ndarray:
        """Convert source audio to target speaker's voice.

        Args:
            source_audio: Path to source audio.
            target_speaker: Target speaker audio path or embedding.
            output_path: Optional path to save output WAV.

        Returns:
            Converted waveform as numpy array.
        """
        if self._converter is None:
            raise RuntimeError("VC model not loaded")

        wav = self._converter.convert(source_audio, target_speaker)

        if output_path is not None:
            from voiceforge.audio.io import save_wav

            save_wav(output_path, wav, 22050)

        return wav
