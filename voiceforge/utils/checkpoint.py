"""Model checkpoint save/load utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    step: int = 0,
    epoch: int = 0,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a training checkpoint.

    Args:
        path: Save path.
        model: Model to save (handles DDP wrapper).
        optimizer: Optional optimizer state.
        scheduler: Optional LR scheduler state.
        step: Current training step.
        epoch: Current epoch.
        extra: Extra metadata to save.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Unwrap DDP
    model_state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()

    checkpoint: Dict[str, Any] = {
        "model": model_state,
        "step": step,
        "epoch": epoch,
    }

    if optimizer is not None:
        checkpoint["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint["scheduler"] = scheduler.state_dict()
    if extra:
        checkpoint.update(extra)

    torch.save(checkpoint, str(path))


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Load a training checkpoint.

    Args:
        path: Checkpoint path.
        model: Model to load weights into.
        optimizer: Optional optimizer to restore.
        scheduler: Optional scheduler to restore.
        strict: Whether to strictly enforce state_dict key matching.

    Returns:
        Checkpoint dict with metadata (step, epoch, etc.).
    """
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)

    # Unwrap DDP
    target = model.module if hasattr(model, "module") else model
    target.load_state_dict(checkpoint["model"], strict=strict)

    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])

    return checkpoint


def load_model_only(
    path: str | Path,
    model: nn.Module,
    strict: bool = True,
) -> nn.Module:
    """Load only model weights (for inference)."""
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model", checkpoint)

    target = model.module if hasattr(model, "module") else model
    target.load_state_dict(state_dict, strict=strict)
    return model
