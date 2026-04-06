"""FastSpeech2 loss functions."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FastSpeech2Loss(nn.Module):
    """Combined loss for FastSpeech2 training.

    Includes mel reconstruction, duration, pitch, and energy losses.
    """

    def forward(
        self,
        mel_pred: torch.Tensor,
        mel_target: torch.Tensor,
        mel_mask: torch.Tensor,
        duration_pred: torch.Tensor,
        duration_target: torch.Tensor,
        pitch_pred: torch.Tensor,
        pitch_target: torch.Tensor,
        energy_pred: torch.Tensor,
        energy_target: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Returns:
            Dict with individual and total losses.
        """
        # Mel reconstruction loss
        mel_loss = F.l1_loss(mel_pred * mel_mask, mel_target * mel_mask)

        # Duration loss (MSE in log domain)
        log_dur_target = torch.log(duration_target.float().clamp(min=1.0))
        text_mask_1d = text_mask.squeeze(1)
        dur_loss = F.mse_loss(
            duration_pred * text_mask_1d,
            log_dur_target * text_mask_1d,
        )

        # Pitch loss
        pitch_loss = F.mse_loss(
            pitch_pred * text_mask_1d,
            pitch_target * text_mask_1d,
        )

        # Energy loss
        energy_loss = F.mse_loss(
            energy_pred * text_mask_1d,
            energy_target * text_mask_1d,
        )

        total = mel_loss + dur_loss + pitch_loss + energy_loss

        return {
            "total": total,
            "mel": mel_loss,
            "duration": dur_loss,
            "pitch": pitch_loss,
            "energy": energy_loss,
        }
