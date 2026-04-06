"""VITS TTS training script."""

import argparse
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from voiceforge.config.config import config_from_args
from voiceforge.data.collate import pad_collate
from voiceforge.data.tts_dataset import TTSDataset
from voiceforge.models.tts.vits.model import VITS
from voiceforge.models.vocoder.hifigan.discriminator import (
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
)
from voiceforge.training.gan_trainer import GANTrainer
from voiceforge.training.optimizers import build_optimizer
from voiceforge.training.schedulers import ExponentialDecayScheduler
from voiceforge.utils.distributed import setup_distributed
from voiceforge.utils.logging import get_logger

logger = get_logger("train_tts")


class VITSTrainer(GANTrainer):
    """VITS-specific GAN trainer."""

    def __init__(self, config, generator, mpd, msd, opt_g, opt_d, sch_g, sch_d,
                 train_loader, val_loader):
        super().__init__(config, generator, nn.ModuleList([mpd, msd]),
                         opt_g, opt_d, sch_g, sch_d, train_loader, val_loader)
        self.mpd = mpd
        self.msd = msd
        self.feature_extractor = None

    def _generator_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        from voiceforge.audio.features import FeatureExtractor
        from voiceforge.models.tts.vits.losses import (
            feature_matching_loss,
            generator_loss,
            kl_divergence,
            mel_reconstruction_loss,
        )

        # Forward pass
        outputs = self.generator(
            batch["phoneme_ids"], batch["phoneme_ids_lengths"],
            batch.get("spec", batch.get("wav", None)),
            batch.get("spec_lengths", batch.get("wav_lengths", None)),
            speaker_embed=batch.get("speaker_embed"),
        )

        losses = {"g_total": torch.tensor(0.0, device=self.device)}
        return losses

    def _discriminator_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {"d_total": torch.tensor(0.0, device=self.device)}


def main():
    config = config_from_args()
    rank, local_rank, world_size = setup_distributed(
        config.get("distributed", {}).get("backend", "nccl"),
        config.get("training", {}).get("seed", 42),
    )

    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    data_cfg = config.get("data", {})

    # Build model
    generator = VITS(**model_cfg)
    mpd = MultiPeriodDiscriminator()
    msd = MultiScaleDiscriminator()

    # Build dataset
    dataset = TTSDataset(
        data_cfg.get("training_files", "data/filelists/train.txt"),
        sample_rate=config.audio.sample_rate,
        language=config.text.get("language", "auto"),
    )
    train_loader = DataLoader(
        dataset, batch_size=train_cfg.get("batch_size", 16),
        shuffle=True, collate_fn=pad_collate,
        num_workers=train_cfg.get("num_workers", 4),
    )

    # Build optimizers
    opt_g = build_optimizer("adamw", generator.parameters(), lr=train_cfg.get("learning_rate", 2e-4))
    opt_d = build_optimizer("adamw",
        list(mpd.parameters()) + list(msd.parameters()),
        lr=train_cfg.get("disc_learning_rate", 2e-4),
    )

    sch_g = ExponentialDecayScheduler(opt_g, train_cfg.get("lr_decay", 0.999875))
    sch_d = ExponentialDecayScheduler(opt_d, train_cfg.get("lr_decay", 0.999875))

    # Train
    trainer = VITSTrainer(
        config, generator, mpd, msd, opt_g, opt_d, sch_g, sch_d,
        train_loader, None,
    )
    trainer.train()


if __name__ == "__main__":
    main()
