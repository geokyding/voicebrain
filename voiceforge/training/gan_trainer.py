"""GAN Trainer: handles Generator/Discriminator alternating training for VITS."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from voiceforge.training.trainer import BaseTrainer
from voiceforge.utils.logging import get_logger

logger = get_logger("gan_trainer")


class GANTrainer(BaseTrainer):
    """Trainer for GAN-based models (VITS, HiFi-GAN).

    Handles alternating Generator and Discriminator training steps.

    Args:
        config: Full configuration.
        generator: Generator model.
        discriminator: Discriminator model.
        opt_g: Generator optimizer.
        opt_d: Discriminator optimizer.
        sch_g: Generator scheduler.
        sch_d: Discriminator scheduler.
        train_loader: Training dataloader.
        val_loader: Validation dataloader.
        loss_fn: Loss computation function.
    """

    def __init__(
        self,
        config: DictConfig,
        generator: nn.Module,
        discriminator: nn.Module,
        opt_g: torch.optim.Optimizer,
        opt_d: torch.optim.Optimizer,
        sch_g: Optional[Any] = None,
        sch_d: Optional[Any] = None,
        train_loader: Optional[DataLoader] = None,
        val_loader: Optional[DataLoader] = None,
    ) -> None:
        # Pass generator as the main model
        super().__init__(config, generator, opt_g, sch_g, train_loader, val_loader)

        self.generator = generator
        self.discriminator = discriminator
        self.opt_g = opt_g
        self.opt_d = opt_d
        self.sch_g = sch_g
        self.sch_d = sch_d

        self.discriminator.to(self.device)
        self.scaler_d = torch.amp.GradScaler("cuda", enabled=self.mixed_precision)

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Alternating G/D training step."""
        losses: Dict[str, float] = {}

        # ====== Discriminator Step ======
        self.opt_d.zero_grad()

        with torch.amp.autocast("cuda", enabled=self.mixed_precision):
            d_losses = self._discriminator_step(batch)

        total_d = d_losses.get("d_total", torch.tensor(0.0))
        if total_d.requires_grad:
            self.scaler_d.scale(total_d).backward()
            self.scaler_d.step(self.opt_d)
            self.scaler_d.update()

        for k, v in d_losses.items():
            losses[k] = v.item() if isinstance(v, torch.Tensor) else v

        # ====== Generator Step ======
        self.opt_g.zero_grad()

        with torch.amp.autocast("cuda", enabled=self.mixed_precision):
            g_losses = self._generator_step(batch)

        total_g = g_losses.get("g_total", torch.tensor(0.0))
        if total_g.requires_grad:
            self.scaler.scale(total_g).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.opt_g)
                torch.nn.utils.clip_grad_norm_(self.generator.parameters(), self.grad_clip)
            self.scaler.step(self.opt_g)
            self.scaler.update()

        for k, v in g_losses.items():
            losses[k] = v.item() if isinstance(v, torch.Tensor) else v

        # Scheduler steps
        if self.sch_g is not None:
            self.sch_g.step()
        if self.sch_d is not None:
            self.sch_d.step()

        return losses

    def _generator_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Override in subclass for model-specific generator loss."""
        return {"g_total": torch.tensor(0.0)}

    def _discriminator_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Override in subclass for model-specific discriminator loss."""
        return {"d_total": torch.tensor(0.0)}

    def eval_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Evaluation step."""
        with torch.amp.autocast("cuda", enabled=self.mixed_precision):
            g_losses = self._generator_step(batch)
        return {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in g_losses.items()}
