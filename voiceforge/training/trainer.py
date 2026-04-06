"""Base Trainer with DDP support and training loop."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from voiceforge.utils.checkpoint import load_checkpoint, save_checkpoint
from voiceforge.utils.distributed import is_main_process
from voiceforge.utils.logging import get_logger

logger = get_logger("trainer")


class BaseTrainer(ABC):
    """Base training loop with checkpoint, logging, and DDP support.

    Subclasses must implement `train_step` and `eval_step`.

    Args:
        config: Full configuration.
        model: Model to train.
        optimizer: Optimizer.
        scheduler: Learning rate scheduler.
        train_loader: Training dataloader.
        val_loader: Validation dataloader.
    """

    def __init__(
        self,
        config: DictConfig,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        train_loader: Optional[DataLoader] = None,
        val_loader: Optional[DataLoader] = None,
    ) -> None:
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.step = 0
        self.epoch = 0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        train_cfg = config.get("training", {})
        self.max_steps = train_cfg.get("max_steps", 500000)
        self.log_interval = train_cfg.get("log_interval", 100)
        self.eval_interval = train_cfg.get("eval_interval", 1000)
        self.save_interval = train_cfg.get("save_interval", 5000)
        self.grad_clip = train_cfg.get("grad_clip", 1.0)
        self.mixed_precision = train_cfg.get("mixed_precision", True)

        self.checkpoint_dir = Path(config.get("paths", {}).get("checkpoint_dir", "checkpoints"))
        self.log_dir = Path(config.get("paths", {}).get("log_dir", "logs"))

        self.writer: Optional[SummaryWriter] = None
        if is_main_process():
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(str(self.log_dir))

        self.scaler = torch.amp.GradScaler("cuda", enabled=self.mixed_precision)
        self.model.to(self.device)

    @abstractmethod
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single training step. Must return dict of loss values."""
        ...

    @abstractmethod
    def eval_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single evaluation step. Must return dict of metric values."""
        ...

    def train(self) -> None:
        """Main training loop."""
        logger.info(f"Starting training from step {self.step}")
        self.model.train()

        while self.step < self.max_steps:
            self.epoch += 1
            if hasattr(self.train_loader, "sampler") and hasattr(
                self.train_loader.sampler, "set_epoch"
            ):
                self.train_loader.sampler.set_epoch(self.epoch)

            for batch in self.train_loader:
                if self.step >= self.max_steps:
                    break

                batch = self._to_device(batch)
                losses = self.train_step(batch)
                self.step += 1

                # Logging
                if self.step % self.log_interval == 0 and is_main_process():
                    self._log_losses(losses, prefix="train")

                # Evaluation
                if self.step % self.eval_interval == 0:
                    self._evaluate()
                    self.model.train()

                # Checkpoint
                if self.step % self.save_interval == 0 and is_main_process():
                    self._save()

        logger.info(f"Training complete at step {self.step}")
        if is_main_process():
            self._save()

    def _evaluate(self) -> None:
        """Run evaluation on validation set."""
        if self.val_loader is None:
            return

        self.model.eval()
        total_metrics: Dict[str, float] = {}
        n_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                batch = self._to_device(batch)
                metrics = self.eval_step(batch)
                for k, v in metrics.items():
                    total_metrics[k] = total_metrics.get(k, 0.0) + v
                n_batches += 1

        if n_batches > 0 and is_main_process():
            avg_metrics = {k: v / n_batches for k, v in total_metrics.items()}
            self._log_losses(avg_metrics, prefix="val")
            logger.info(f"Step {self.step} eval: {avg_metrics}")

    def _save(self) -> None:
        path = self.checkpoint_dir / f"checkpoint_{self.step:08d}.pt"
        save_checkpoint(path, self.model, self.optimizer, self.scheduler, self.step, self.epoch)
        logger.info(f"Saved checkpoint: {path}")

    def _log_losses(self, losses: Dict[str, float], prefix: str = "train") -> None:
        if self.writer is None:
            return
        for k, v in losses.items():
            self.writer.add_scalar(f"{prefix}/{k}", v, self.step)

    def _to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    def load(self, checkpoint_path: str) -> None:
        """Resume training from checkpoint."""
        info = load_checkpoint(checkpoint_path, self.model, self.optimizer, self.scheduler)
        self.step = info.get("step", 0)
        self.epoch = info.get("epoch", 0)
        logger.info(f"Resumed from step {self.step}, epoch {self.epoch}")
