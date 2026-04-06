"""Tests for inference pipeline and utilities."""

import torch


class TestConfig:
    """Test configuration system."""

    def test_load_base_config(self):
        from voiceforge.config.config import load_config

        config = load_config("configs/base.yaml")
        assert config.audio.sample_rate == 22050
        assert config.audio.n_mels == 80
        assert config.training.seed == 42

    def test_merge_configs(self):
        from voiceforge.config.config import merge_configs

        config = merge_configs(
            "configs/base.yaml",
            "configs/tts/vits_base.yaml",
        )
        # Base values should be present
        assert config.audio.sample_rate == 22050
        # Task-specific values should override/add
        assert config.model.name == "vits"

    def test_cli_override(self):
        from voiceforge.config.config import merge_configs

        config = merge_configs(
            "configs/base.yaml",
            cli_overrides=["training.seed=123"],
        )
        assert config.training.seed == 123


class TestCollate:
    """Test data collation."""

    def test_pad_collate_1d(self):
        from voiceforge.data.collate import pad_collate

        batch = [
            {"phoneme_ids": torch.LongTensor([1, 2, 3]), "speaker_id": 0},
            {"phoneme_ids": torch.LongTensor([4, 5]), "speaker_id": 1},
        ]
        result = pad_collate(batch)

        assert result["phoneme_ids"].shape == (2, 3)
        assert result["phoneme_ids_lengths"].tolist() == [3, 2]
        assert result["speaker_id"].tolist() == [0, 1]
        # Check padding is zero
        assert result["phoneme_ids"][1, 2] == 0

    def test_pad_collate_2d(self):
        from voiceforge.data.collate import pad_collate

        batch = [
            {"mel": torch.randn(80, 50)},
            {"mel": torch.randn(80, 30)},
        ]
        result = pad_collate(batch)

        assert result["mel"].shape == (2, 80, 50)
        assert result["mel_lengths"].tolist() == [50, 30]


class TestMetrics:
    """Test evaluation metrics."""

    def test_cosine_similarity(self):
        from voiceforge.utils.metrics import cosine_similarity

        a = torch.tensor([1.0, 0.0, 0.0])
        b = torch.tensor([1.0, 0.0, 0.0])
        assert cosine_similarity(a, b).item() == 1.0

        c = torch.tensor([-1.0, 0.0, 0.0])
        assert cosine_similarity(a, c).item() == -1.0

    def test_compute_accuracy(self):
        from voiceforge.utils.metrics import compute_accuracy

        preds = torch.tensor([0, 1, 2, 0])
        targets = torch.tensor([0, 1, 2, 1])
        acc = compute_accuracy(preds, targets)
        assert acc == 0.75

    def test_compute_eer(self):
        import numpy as np

        from voiceforge.utils.metrics import compute_eer

        # Simple case: perfect separation
        scores = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3])
        labels = np.array([1, 1, 1, 0, 0, 0])
        eer, threshold = compute_eer(scores, labels)
        assert 0.0 <= eer <= 0.5


class TestCheckpoint:
    """Test checkpoint save/load."""

    def test_save_load_roundtrip(self, tmp_path):
        from voiceforge.utils.checkpoint import load_checkpoint, save_checkpoint

        model = torch.nn.Linear(10, 5)
        optimizer = torch.optim.Adam(model.parameters())

        path = tmp_path / "test_ckpt.pt"
        save_checkpoint(path, model, optimizer, step=100, epoch=5)

        model2 = torch.nn.Linear(10, 5)
        optimizer2 = torch.optim.Adam(model2.parameters())
        info = load_checkpoint(path, model2, optimizer2)

        assert info["step"] == 100
        assert info["epoch"] == 5

        # Check weights match
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.allclose(p1, p2)


class TestPipeline:
    """Test VoiceForgePipeline initialization."""

    def test_pipeline_creation(self):
        from voiceforge.inference.pipeline import VoiceForgePipeline

        pipeline = VoiceForgePipeline(device="cpu")
        # Should not raise
        assert pipeline.device == torch.device("cpu")

    def test_pipeline_without_models_raises(self):
        import pytest

        from voiceforge.inference.pipeline import VoiceForgePipeline

        pipeline = VoiceForgePipeline(device="cpu")

        with pytest.raises(RuntimeError, match="TTS model not loaded"):
            pipeline.synthesize("test")

        with pytest.raises(RuntimeError, match="Speaker encoder not loaded"):
            pipeline.verify("a.wav", "b.wav")

        with pytest.raises(RuntimeError, match="VC model not loaded"):
            pipeline.convert("a.wav", "b.wav")
