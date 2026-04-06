"""Collate functions with dynamic padding for variable-length sequences."""

from __future__ import annotations

from typing import Dict, List

import torch


def pad_collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """General-purpose collate that pads variable-length tensors.

    Handles common keys: phoneme_ids, wav, mel, speaker_id, speaker_embed.
    All 1-D and 2-D tensors are padded to the max length in the batch.
    Scalars (speaker_id) are stacked.

    Returns:
        Dict of batched tensors with *_lengths tensors for padded sequences.
    """
    keys = batch[0].keys()
    result: Dict[str, torch.Tensor] = {}

    for key in keys:
        values = [item[key] for item in batch]

        if isinstance(values[0], (int, float)):
            result[key] = torch.LongTensor(values)
            continue

        if not isinstance(values[0], torch.Tensor):
            continue

        if values[0].dim() == 0:
            # Scalar tensors
            result[key] = torch.stack(values)
        elif values[0].dim() == 1:
            # 1-D: sequences (phoneme_ids, wav, etc.)
            lengths = torch.LongTensor([v.shape[0] for v in values])
            max_len = lengths.max().item()
            padded = torch.zeros(len(values), max_len, dtype=values[0].dtype)
            for i, v in enumerate(values):
                padded[i, : v.shape[0]] = v
            result[key] = padded
            result[f"{key}_lengths"] = lengths
        elif values[0].dim() == 2:
            # 2-D: spectrograms [feat_dim, time]
            feat_dim = values[0].shape[0]
            lengths = torch.LongTensor([v.shape[1] for v in values])
            max_len = lengths.max().item()
            padded = torch.zeros(len(values), feat_dim, max_len, dtype=values[0].dtype)
            for i, v in enumerate(values):
                padded[i, :, : v.shape[1]] = v
            result[key] = padded
            result[f"{key}_lengths"] = lengths
        else:
            # Higher-dim: just stack (assumes same shape)
            result[key] = torch.stack(values)

    return result
