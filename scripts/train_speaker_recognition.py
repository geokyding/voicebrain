"""Speaker recognition training script (ECAPA-TDNN + AAM-Softmax)."""

from typing import Dict

import torch
from torch.utils.data import DataLoader

from voiceforge.config.config import config_from_args
from voiceforge.data.collate import pad_collate
from voiceforge.data.speaker_dataset import SpeakerDataset
from voiceforge.models.speaker_recognition.classifier import SpeakerClassifier
from voiceforge.training.optimizers import build_optimizer
from voiceforge.training.schedulers import WarmupCosineScheduler
from voiceforge.training.trainer import BaseTrainer
from voiceforge.utils.distributed import setup_distributed
from voiceforge.utils.logging import get_logger

logger = get_logger("train_speaker_recognition")


class SpeakerRecognitionTrainer(BaseTrainer):
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self.optimizer.zero_grad()

        with torch.amp.autocast("cuda", enabled=self.mixed_precision):
            result = self.model(batch["mel"], labels=batch["speaker_id"])

        loss = result["loss"]
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()

        if self.scheduler:
            self.scheduler.step()

        return {"loss": loss.item(), "accuracy": result["accuracy"].item()}

    def eval_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        result = self.model(batch["mel"], labels=batch["speaker_id"])
        return {"loss": result["loss"].item(), "accuracy": result["accuracy"].item()}


def main():
    config = config_from_args()
    setup_distributed(seed=config.get("training", {}).get("seed", 42))

    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})

    model = SpeakerClassifier(
        encoder_name=model_cfg.get("name", "ecapa_tdnn"),
        n_classes=model_cfg.get("n_classes", 7000),
        embedding_dim=model_cfg.get("embedding_dim", 192),
        margin=model_cfg.get("aam_margin", 0.2),
        scale=model_cfg.get("aam_scale", 30),
        channels=model_cfg.get("channels", 1024),
    )

    dataset = SpeakerDataset(
        config.get("data", {}).get("training_files", "data/filelists/speaker_train.txt"),
        sample_rate=config.audio.sample_rate,
    )
    train_loader = DataLoader(
        dataset, batch_size=train_cfg.get("batch_size", 128),
        shuffle=True, collate_fn=pad_collate,
        num_workers=train_cfg.get("num_workers", 4),
    )

    optimizer = build_optimizer("adamw", model.parameters(), lr=train_cfg.get("learning_rate", 1e-3))
    scheduler = WarmupCosineScheduler(optimizer, warmup_steps=train_cfg.get("warmup_steps", 2000),
                                       max_steps=train_cfg.get("max_steps", 200000))

    trainer = SpeakerRecognitionTrainer(config, model, optimizer, scheduler, train_loader, None)
    trainer.train()


if __name__ == "__main__":
    main()
