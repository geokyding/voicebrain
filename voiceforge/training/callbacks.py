"""Training callbacks: checkpoint, logging, early stopping."""

from __future__ import annotations

from abc import ABC
from pathlib import Path
from typing import Any, Dict

from voiceforge.utils.logging import get_logger

logger = get_logger("callbacks")


class Callback(ABC):
    """Abstract callback interface."""

    def on_train_start(self, trainer: Any) -> None:
        pass

    def on_train_end(self, trainer: Any) -> None:
        pass

    def on_step_end(self, trainer: Any, losses: Dict[str, float]) -> None:
        pass

    def on_eval_end(self, trainer: Any, metrics: Dict[str, float]) -> None:
        pass


class BestModelCallback(Callback):
    """Save the best model based on a monitored metric."""

    def __init__(
        self,
        monitor: str = "val/loss",
        mode: str = "min",
        save_path: str = "checkpoints/best_model.pt",
    ) -> None:
        self.monitor = monitor
        self.mode = mode
        self.save_path = Path(save_path)
        self.best_value = float("inf") if mode == "min" else float("-inf")

    def on_eval_end(self, trainer: Any, metrics: Dict[str, float]) -> None:
        value = metrics.get(self.monitor)
        if value is None:
            return

        improved = (
            (self.mode == "min" and value < self.best_value)
            or (self.mode == "max" and value > self.best_value)
        )

        if improved:
            self.best_value = value
            from voiceforge.utils.checkpoint import save_checkpoint

            save_checkpoint(self.save_path, trainer.model, step=trainer.step)
            logger.info(f"New best {self.monitor}: {value:.6f} at step {trainer.step}")


class EarlyStoppingCallback(Callback):
    """Stop training if metric doesn't improve for N evaluations."""

    def __init__(
        self,
        monitor: str = "val/loss",
        patience: int = 10,
        mode: str = "min",
    ) -> None:
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self.best_value = float("inf") if mode == "min" else float("-inf")
        self.counter = 0

    def on_eval_end(self, trainer: Any, metrics: Dict[str, float]) -> None:
        value = metrics.get(self.monitor)
        if value is None:
            return

        improved = (
            (self.mode == "min" and value < self.best_value)
            or (self.mode == "max" and value > self.best_value)
        )

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                logger.info(
                    f"Early stopping: {self.monitor} hasn't improved for "
                    f"{self.patience} evaluations. Best: {self.best_value:.6f}"
                )
                trainer.max_steps = trainer.step  # Signal to stop
