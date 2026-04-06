"""Tests for model architectures: forward pass smoke tests."""

import torch


class TestSpeakerEncoders:
    """Smoke tests for speaker encoder forward passes."""

    def test_ge2e_forward(self):
        from voiceforge.models.speaker_encoder.ge2e import GE2ESpeakerEncoder

        model = GE2ESpeakerEncoder(n_mels=80, hidden_dim=64, embedding_dim=64, num_layers=2)
        mel = torch.randn(2, 80, 100)  # [B, mels, T]
        emb = model(mel)

        assert emb.shape == (2, 64)
        # Check L2 normalized
        norms = emb.norm(dim=-1)
        assert torch.allclose(norms, torch.ones(2), atol=1e-5)

    def test_ecapa_tdnn_forward(self):
        from voiceforge.models.speaker_encoder.ecapa_tdnn import ECAPATDNN

        model = ECAPATDNN(n_mels=80, channels=128, embedding_dim=64, scale=4)
        mel = torch.randn(2, 80, 200)
        emb = model(mel)

        assert emb.shape == (2, 64)
        norms = emb.norm(dim=-1)
        assert torch.allclose(norms, torch.ones(2), atol=1e-5)

    def test_resnet_se34_forward(self):
        from voiceforge.models.speaker_encoder.resnet_se import ResNetSE34

        model = ResNetSE34(n_mels=80, embedding_dim=64, layers=[1, 1, 1, 1])
        mel = torch.randn(2, 80, 200)
        emb = model(mel)

        assert emb.shape == (2, 64)

    def test_ge2e_loss(self):
        from voiceforge.models.speaker_encoder.ge2e import GE2ELoss

        loss_fn = GE2ELoss()
        # 4 speakers, 3 utterances each
        embeddings = torch.randn(12, 64)
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
        loss = loss_fn(embeddings, num_speakers=4, num_utts=3)

        assert loss.dim() == 0  # scalar
        assert loss.item() > 0


class TestVITS:
    """Smoke tests for VITS model."""

    def test_vits_infer(self):
        from voiceforge.models.tts.vits.model import VITS

        model = VITS(
            n_vocab=100, inter_channels=32, hidden_channels=32,
            filter_channels=64, n_heads=2, n_layers=2,
            n_speakers=0, gin_channels=32,
            use_speaker_encoder=False,
            spec_channels=513, n_flow_layers=2,
            upsample_rates=[8, 8],
            upsample_initial_channel=64,
            upsample_kernel_sizes=[16, 16],
            resblock_kernel_sizes=[3],
            resblock_dilation_sizes=[[1, 3]],
        )
        model.eval()

        text = torch.randint(0, 100, (1, 10))
        text_lengths = torch.LongTensor([10])

        with torch.no_grad():
            wav = model.infer(text, text_lengths)

        assert wav.dim() == 3  # [B, 1, T]
        assert wav.shape[0] == 1
        assert wav.shape[2] > 0


class TestFastSpeech2:
    """Smoke tests for FastSpeech2."""

    def test_fastspeech2_forward(self):
        from voiceforge.models.tts.fastspeech2.model import FastSpeech2

        model = FastSpeech2(
            n_vocab=100, encoder_hidden=64, encoder_layers=2,
            encoder_heads=2, decoder_hidden=64, decoder_layers=2,
            decoder_heads=2, n_mels=80, n_speakers=0,
            use_speaker_encoder=False,
        )

        text = torch.randint(0, 100, (1, 10))
        text_lengths = torch.LongTensor([10])
        duration = torch.randint(1, 5, (1, 10))

        result = model(text, text_lengths, duration_target=duration)

        assert "mel_pred" in result
        assert result["mel_pred"].shape[1] == 80  # n_mels


class TestAutoVC:
    """Smoke tests for AutoVC."""

    def test_autovc_forward(self):
        from voiceforge.models.voice_conversion.autovc.model import AutoVC

        model = AutoVC(
            n_mels=80, encoder_dim=64, decoder_dim=64,
            encoder_layers=1, decoder_layers=1,
            freq_downsample=8, gin_channels=32,
        )

        mel = torch.randn(1, 80, 64)
        spk = torch.randn(1, 32)

        result = model(mel, spk, spk)

        assert "mel_after" in result
        assert result["mel_after"].shape == mel.shape


class TestHiFiGAN:
    """Smoke tests for HiFi-GAN."""

    def test_generator_forward(self):
        from voiceforge.models.vocoder.hifigan.generator import HiFiGANGenerator

        model = HiFiGANGenerator(
            n_mels=80,
            upsample_rates=[8, 8],
            upsample_initial_channel=64,
            upsample_kernel_sizes=[16, 16],
            resblock_kernel_sizes=[3],
            resblock_dilation_sizes=[[1, 3]],
        )

        mel = torch.randn(1, 80, 10)
        wav = model(mel)

        assert wav.dim() == 3
        assert wav.shape[0] == 1
        assert wav.shape[1] == 1
        # Output length should be mel_length * prod(upsample_rates)
        expected_length = 10 * 8 * 8  # 640
        assert wav.shape[2] == expected_length

    def test_discriminator_forward(self):
        from voiceforge.models.vocoder.hifigan.discriminator import (
            MultiPeriodDiscriminator,
            MultiScaleDiscriminator,
        )

        mpd = MultiPeriodDiscriminator()
        msd = MultiScaleDiscriminator()

        wav_real = torch.randn(1, 1, 8192)
        wav_fake = torch.randn(1, 1, 8192)

        r_out, f_out, r_fmap, f_fmap = mpd(wav_real, wav_fake)
        assert len(r_out) == 5  # 5 periods
        assert len(f_out) == 5

        r_out, f_out, r_fmap, f_fmap = msd(wav_real, wav_fake)
        assert len(r_out) == 3  # 3 scales


class TestSpeakerRecognition:
    """Smoke tests for speaker recognition."""

    def test_aam_softmax(self):
        from voiceforge.models.speaker_recognition.losses import AAMSoftmax

        loss_fn = AAMSoftmax(n_classes=10, embedding_dim=64)
        embeddings = torch.randn(4, 64)
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
        labels = torch.randint(0, 10, (4,))

        loss, accuracy = loss_fn(embeddings, labels)
        assert loss.dim() == 0
        assert 0.0 <= accuracy.item() <= 1.0

    def test_speaker_verifier(self):
        from voiceforge.models.speaker_recognition.verification import SpeakerVerifier

        verifier = SpeakerVerifier(threshold=0.5)

        # Enroll a speaker
        embeddings = [torch.randn(64) for _ in range(3)]
        avg = verifier.enroll("speaker_A", embeddings)
        assert avg.shape == (64,)

        # Verify
        query = torch.randn(64)
        is_same, score = verifier.verify(query, avg)
        assert isinstance(is_same, bool)
        assert -1.0 <= score <= 1.0

        # Identify
        results = verifier.identify(query, top_k=1)
        assert len(results) == 1
        assert results[0][0] == "speaker_A"


class TestRegistry:
    """Test model registry system."""

    def test_models_registered(self):
        from voiceforge.config.registry import ENCODER_REGISTRY, MODEL_REGISTRY

        # Import to trigger registration
        import voiceforge.models.speaker_encoder.ge2e  # noqa: F401
        import voiceforge.models.speaker_encoder.ecapa_tdnn  # noqa: F401
        import voiceforge.models.tts.vits.model  # noqa: F401

        assert "ge2e" in ENCODER_REGISTRY
        assert "ecapa_tdnn" in ENCODER_REGISTRY
        assert "vits" in MODEL_REGISTRY

    def test_build_from_registry(self):
        from voiceforge.config.registry import ENCODER_REGISTRY

        import voiceforge.models.speaker_encoder.ge2e  # noqa: F401

        encoder = ENCODER_REGISTRY.build("ge2e", n_mels=80, hidden_dim=64, embedding_dim=64)
        assert encoder is not None

        mel = torch.randn(1, 80, 100)
        emb = encoder(mel)
        assert emb.shape == (1, 64)
