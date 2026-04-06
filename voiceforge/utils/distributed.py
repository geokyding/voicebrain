"""Distributed training utilities (DDP/FSDP)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch
import torch.distributed as dist


def setup_distributed(
    backend: str = "nccl",
    seed: int = 42,
) -> tuple[int, int, int]:
    """Initialize distributed training.

    Returns:
        Tuple of (rank, local_rank, world_size).
    """
    if not dist.is_initialized():
        rank = int(os.environ.get("RANK", 0))
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))

        if world_size > 1:
            dist.init_process_group(backend=backend)
            torch.cuda.set_device(local_rank)
    else:
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = dist.get_world_size()

    set_seed(seed + rank)
    return rank, local_rank, world_size


def cleanup_distributed() -> None:
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    """Check if current process is the main (rank 0) process."""
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def reduce_tensor(tensor: torch.Tensor, world_size: int) -> torch.Tensor:
    """Average a tensor across all processes."""
    if world_size <= 1:
        return tensor
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= world_size
    return rt
