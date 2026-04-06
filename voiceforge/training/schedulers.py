"""Learning rate schedulers."""

from __future__ import annotations

import math

import torch
from torch.optim.lr_scheduler import _LRScheduler


class WarmupCosineScheduler(_LRScheduler):
    """Cosine annealing with linear warmup.

    Args:
        optimizer: Optimizer.
        warmup_steps: Number of linear warmup steps.
        max_steps: Total training steps.
        min_lr: Minimum learning rate.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int = 4000,
        max_steps: int = 500000,
        min_lr: float = 1e-6,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = max(1, self.last_epoch)
        if step < self.warmup_steps:
            scale = step / self.warmup_steps
        else:
            progress = (step - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [max(self.min_lr, base_lr * scale) for base_lr in self.base_lrs]


class ExponentialDecayScheduler(_LRScheduler):
    """Exponential LR decay (used in VITS).

    lr = initial_lr * decay_rate ^ step
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        decay_rate: float = 0.999875,
        last_epoch: int = -1,
    ) -> None:
        self.decay_rate = decay_rate
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return [
            base_lr * (self.decay_rate ** self.last_epoch)
            for base_lr in self.base_lrs
        ]


class NoamScheduler(_LRScheduler):
    """Noam learning rate schedule (Transformer warm-up).

    lr = d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5))
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        d_model: int = 256,
        warmup_steps: int = 4000,
        last_epoch: int = -1,
    ) -> None:
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = max(1, self.last_epoch)
        scale = self.d_model ** (-0.5) * min(
            step ** (-0.5),
            step * self.warmup_steps ** (-1.5),
        )
        return [base_lr * scale for base_lr in self.base_lrs]
