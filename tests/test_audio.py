"""Tests for audio processing modules."""

import numpy as np
import torch

from voiceforge.audio.vad import energy_vad


class TestFeatureExtractor:
    """Test FeatureExtractor with various inputs."""

    def _make_extractor(self):
        from omegaconf import OmegaConf

        from voiceforge.audio.features import FeatureExtractor

        config = OmegaConf.create({
            "sample_rate": 22050, "n_fft": 1024, "hop_length": 256,
            "win_length": 1024, "n_mels": 80, "fmin": 0, "fmax": 8000,
        })
        return FeatureExtractor(config)

    def test_mel_spectrogram_shape(self):
        extractor = self._make_extractor()
        wav = torch.randn(22050)  # 1 second at 22050Hz
        mel = extractor.mel_spectrogram(wav)
        assert mel.dim() == 2
        assert mel.shape[0] == 80  # n_mels
        assert mel.shape[1] > 0  # time frames

    def test_mel_spectrogram_batched(self):
        extractor = self._make_extractor()
        wav = torch.randn(2, 22050)  # batch of 2
        mel = extractor.mel_spectrogram(wav)
        assert mel.dim() == 3
        assert mel.shape[0] == 2
        assert mel.shape[1] == 80

    def test_stft_shape(self):
        extractor = self._make_extractor()
        wav = torch.randn(22050)
        spec = extractor.stft(wav)
        assert spec.dim() == 2
        assert spec.shape[0] == 1024 // 2 + 1  # n_fft//2+1 = 513

    def test_energy(self):
        extractor = self._make_extractor()
        wav = torch.randn(22050)
        energy = extractor.energy(wav)
        assert energy.dim() == 1
        assert energy.shape[0] > 0
        assert (energy >= 0).all()


class TestAudioProcessor:
    """Test AudioProcessor utilities."""

    def test_normalize(self):
        from omegaconf import OmegaConf

        from voiceforge.audio.processor import AudioProcessor

        config = OmegaConf.create({"sample_rate": 22050, "max_wav_value": 32768.0})
        proc = AudioProcessor(config)

        wav = torch.randn(1, 22050) * 0.5
        normalized = proc.normalize(wav)
        assert normalized.abs().max() <= 1.0 + 1e-6

    def test_trim_silence(self):
        from omegaconf import OmegaConf

        from voiceforge.audio.processor import AudioProcessor

        config = OmegaConf.create({"sample_rate": 22050, "max_wav_value": 32768.0})
        proc = AudioProcessor(config)

        # Create signal with silence at start/end
        silence = torch.zeros(5000)
        signal = torch.randn(10000) * 0.5
        wav = torch.cat([silence, signal, silence])

        trimmed = proc.trim_silence(wav)
        assert trimmed.shape[0] < wav.shape[0]

    def test_to_mono(self):
        from omegaconf import OmegaConf

        from voiceforge.audio.processor import AudioProcessor

        config = OmegaConf.create({"sample_rate": 22050, "max_wav_value": 32768.0})
        proc = AudioProcessor(config)

        stereo = torch.randn(2, 22050)
        mono = proc.to_mono(stereo)
        assert mono.shape[0] == 1


class TestVAD:
    """Test Voice Activity Detection."""

    def test_energy_vad_returns_segments(self):
        wav = np.concatenate([
            np.zeros(5000),
            np.random.randn(10000) * 0.5,
            np.zeros(5000),
        ])
        segments = energy_vad(wav, sr=22050)
        assert len(segments) > 0
        for start, end in segments:
            assert start >= 0
            assert end > start
            assert end <= len(wav)

    def test_energy_vad_with_tensor(self):
        wav = torch.randn(22050)
        segments = energy_vad(wav, sr=22050)
        assert len(segments) > 0


class TestAugment:
    """Test audio augmentation."""

    def test_add_noise(self):
        from voiceforge.audio.augment import add_noise

        wav = torch.randn(22050)
        noisy = add_noise(wav, snr_db=20.0)
        assert noisy.shape == wav.shape
        # Noisy signal should be different from clean
        assert not torch.allclose(noisy, wav)

    def test_speed_perturb(self):
        from voiceforge.audio.augment import speed_perturb

        wav = torch.randn(1, 22050)
        perturbed = speed_perturb(wav, sr=22050, factor=0.9)
        assert perturbed.shape[0] == 1
        # Changed speed -> different length
        assert perturbed.shape[1] != wav.shape[1]

    def test_random_gain(self):
        from voiceforge.audio.augment import random_gain

        wav = torch.randn(22050)
        gained = random_gain(wav, min_db=6.0, max_db=6.0)  # Fixed 6dB gain
        assert gained.shape == wav.shape
