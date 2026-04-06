"""Voice conversion training script."""

from typing import Dict

import torch
from torch.utils.data import DataLoader

from voiceforge.config.config import config_from_args
from voiceforge.data.collate import pad_collate
from voiceforge.data.vc_dataset import VCDataset
from voiceforge.training.optimizers import build_optimizer
from voiceforge.training.trainer import BaseTrainer
from voiceforge.utils.distributed import setup_distributed
from voiceforge.utils.logging import get_logger

logger = get_logger("train_vc")


class VCTrainer(BaseTrainer):
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self.optimizer.zero_grad()

        with torch.amp.autocast("cuda", enabled=self.mixed_precision):
            # Self-reconstruction during training
            result = self.model(
                batch["src_mel"],
                batch.get("tgt_speaker_embed", batch.get("speaker_embed")),
                batch.get("tgt_speaker_embed", batch.get("speaker_embed")),
            )
            mel_target = batch["src_mel"]
            loss = torch.nn.functional.l1_loss(result["mel_after"], mel_target)

        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        if self.scheduler:
            self.scheduler.step()

        return {"loss": loss.item()}

    def eval_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        result = self.model(
            batch["src_mel"],
            batch.get("tgt_speaker_embed", batch.get("speaker_embed")),
            batch.get("tgt_speaker_embed", batch.get("speaker_embed")),
        )
        loss = torch.nn.functional.l1_loss(result["mel_after"], batch["src_mel"])
        return {"loss": loss.item()}


def main():
    config = config_from_args()
    setup_distributed(seed=config.get("training", {}).get("seed", 42))

    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})

    from voiceforge.config.registry import MODEL_REGISTRY
    model = MODEL_REGISTRY.build(model_cfg.get("name", "autovc"), **model_cfg)

    dataset = VCDataset(
        config.get("data", {}).get("training_files", "data/filelists/vc_train.txt"),
        sample_rate=config.audio.sample_rate,
    )
    train_loader = DataLoader(
        dataset, batch_size=train_cfg.get("batch_size", 4),
        shuffle=True, collate_fn=pad_collate,
        num_workers=train_cfg.get("num_workers", 4),
    )

    optimizer = build_optimizer("adam", model.parameters(), lr=train_cfg.get("learning_rate", 1e-4))

    trainer = VCTrainer(config, model, optimizer, None, train_loader, None)
    trainer.train()


if __name__ == "__main__":
    main()
