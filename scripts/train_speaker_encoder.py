"""Speaker encoder training script (GE2E)."""

from typing import Dict

import torch
from torch.utils.data import DataLoader

from voiceforge.config.config import config_from_args
from voiceforge.data.collate import pad_collate
from voiceforge.data.speaker_dataset import SpeakerDataset
from voiceforge.models.speaker_encoder.ge2e import GE2ELoss, GE2ESpeakerEncoder
from voiceforge.training.optimizers import build_optimizer
from voiceforge.training.trainer import BaseTrainer
from voiceforge.utils.distributed import setup_distributed
from voiceforge.utils.logging import get_logger

logger = get_logger("train_speaker_encoder")


class SpeakerEncoderTrainer(BaseTrainer):
    """GE2E speaker encoder trainer."""

    def __init__(self, config, model, optimizer, scheduler, train_loader, val_loader,
                 ge2e_loss, num_speakers_per_batch, num_utts_per_speaker):
        super().__init__(config, model, optimizer, scheduler, train_loader, val_loader)
        self.ge2e_loss = ge2e_loss
        self.n_speakers = num_speakers_per_batch
        self.n_utts = num_utts_per_speaker

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self.optimizer.zero_grad()

        mel = batch["mel"]  # [N*M, n_mels, T]
        embeddings = self.model(mel)  # [N*M, D]

        loss = self.ge2e_loss(embeddings, self.n_speakers, self.n_utts)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()

        if self.scheduler:
            self.scheduler.step()

        return {"loss": loss.item()}

    def eval_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        mel = batch["mel"]
        embeddings = self.model(mel)
        loss = self.ge2e_loss(embeddings, self.n_speakers, self.n_utts)
        return {"loss": loss.item()}


def main():
    config = config_from_args()
    setup_distributed(seed=config.get("training", {}).get("seed", 42))

    model = GE2ESpeakerEncoder()
    ge2e_loss = GE2ELoss()

    train_cfg = config.get("training", {})
    data_cfg = config.get("data", {})

    dataset = SpeakerDataset(
        data_cfg.get("training_files", "data/filelists/speaker_train.txt"),
        sample_rate=config.audio.sample_rate,
    )
    train_loader = DataLoader(
        dataset, batch_size=train_cfg.get("batch_size", 64),
        shuffle=True, collate_fn=pad_collate,
        num_workers=train_cfg.get("num_workers", 4),
    )

    optimizer = build_optimizer("adam", model.parameters(), lr=train_cfg.get("learning_rate", 1e-4))

    trainer = SpeakerEncoderTrainer(
        config, model, optimizer, None, train_loader, None,
        ge2e_loss,
        num_speakers_per_batch=train_cfg.get("num_speakers_per_batch", 64),
        num_utts_per_speaker=train_cfg.get("num_utts_per_speaker", 10),
    )
    trainer.train()


if __name__ == "__main__":
    main()
