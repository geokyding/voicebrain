"""Optimizer factory."""

from __future__ import annotations

from typing import Any, Iterator

import torch
import torch.nn as nn


def build_optimizer(
    name: str,
    params: Iterator[nn.Parameter],
    lr: float = 2e-4,
    weight_decay: float = 0.01,
    **kwargs: Any,
) -> torch.optim.Optimizer:
    """Build optimizer by name.

    Args:
        name: Optimizer name ("adamw", "adam", "sgd").
        params: Model parameters.
        lr: Learning rate.
        weight_decay: Weight decay.

    Returns:
        Configured optimizer.
    """
    name = name.lower()
    if name == "adamw":
        return torch.optim.AdamW(
            params, lr=lr, weight_decay=weight_decay,
            betas=kwargs.get("betas", (0.8, 0.99)),
            eps=kwargs.get("eps", 1e-9),
        )
    elif name == "adam":
        return torch.optim.Adam(
            params, lr=lr, weight_decay=weight_decay,
            betas=kwargs.get("betas", (0.9, 0.999)),
        )
    elif name == "sgd":
        return torch.optim.SGD(
            params, lr=lr, weight_decay=weight_decay,
            momentum=kwargs.get("momentum", 0.9),
        )
    else:
        raise ValueError(f"Unknown optimizer: {name}. Choose from: adamw, adam, sgd")
