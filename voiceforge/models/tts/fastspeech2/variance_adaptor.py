"""FastSpeech2 Variance Adaptor: pitch, energy, and duration prediction."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class VariancePredictor(nn.Module):
    """Shared predictor architecture for pitch, energy, and duration."""

    def __init__(
        self,
        hidden_channels: int = 256,
        kernel_size: int = 3,
        n_layers: int = 2,
        p_dropout: float = 0.5,
    ) -> None:
        super().__init__()
        layers = []
        for _ in range(n_layers):
            layers.extend([
                nn.Conv1d(hidden_channels, hidden_channels, kernel_size,
                          padding=kernel_size // 2),
                nn.ReLU(),
                nn.LayerNorm(hidden_channels),
                nn.Dropout(p_dropout),
            ])
        self.conv_layers = nn.ModuleList(layers)
        self.proj = nn.Linear(hidden_channels, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, T]
            mask: [B, 1, T]

        Returns:
            [B, T] predictions.
        """
        for i in range(0, len(self.conv_layers), 4):
            x = self.conv_layers[i](x * mask)      # Conv1d
            x = self.conv_layers[i + 1](x)          # ReLU
            x = x.transpose(1, 2)
            x = self.conv_layers[i + 2](x)          # LayerNorm
            x = x.transpose(1, 2)
            x = self.conv_layers[i + 3](x)          # Dropout

        x = self.proj(x.transpose(1, 2)).squeeze(-1)  # [B, T]
        return x


class VarianceAdaptor(nn.Module):
    """FastSpeech2 Variance Adaptor.

    Predicts and applies duration, pitch, and energy variance information.

    Args:
        hidden_channels: Hidden dimension.
        kernel_size: Conv kernel size.
        n_layers: Predictor layers.
        p_dropout: Dropout rate.
        pitch_bins: Number of pitch quantization bins.
        energy_bins: Number of energy quantization bins.
    """

    def __init__(
        self,
        hidden_channels: int = 256,
        kernel_size: int = 3,
        n_layers: int = 2,
        p_dropout: float = 0.5,
        pitch_bins: int = 256,
        energy_bins: int = 256,
    ) -> None:
        super().__init__()
        self.duration_predictor = VariancePredictor(
            hidden_channels, kernel_size, n_layers, p_dropout
        )
        self.pitch_predictor = VariancePredictor(
            hidden_channels, kernel_size, n_layers, p_dropout
        )
        self.energy_predictor = VariancePredictor(
            hidden_channels, kernel_size, n_layers, p_dropout
        )

        self.pitch_embedding = nn.Embedding(pitch_bins, hidden_channels)
        self.energy_embedding = nn.Embedding(energy_bins, hidden_channels)

        # Pitch/energy quantization bins (initialized during preprocessing)
        self.register_buffer("pitch_bins", torch.linspace(0, 800, pitch_bins - 1))
        self.register_buffer("energy_bins", torch.linspace(0, 1, energy_bins - 1))

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        duration_target: Optional[torch.Tensor] = None,
        pitch_target: Optional[torch.Tensor] = None,
        energy_target: Optional[torch.Tensor] = None,
        duration_scale: float = 1.0,
        pitch_scale: float = 1.0,
        energy_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            x: [B, C, T_text] encoder output.
            x_mask: [B, 1, T_text]
            duration_target: [B, T_text] ground truth durations (training).
            pitch_target: [B, T_text] ground truth pitch (training).
            energy_target: [B, T_text] ground truth energy (training).

        Returns:
            Dict with expanded output and predictions.
        """
        # Duration prediction
        dur_pred = self.duration_predictor(x, x_mask)  # [B, T_text]

        if duration_target is not None:
            duration = duration_target
        else:
            duration = (torch.exp(dur_pred) * duration_scale).clamp(min=1).long()

        # Pitch prediction
        pitch_pred = self.pitch_predictor(x, x_mask)
        if pitch_target is not None:
            pitch = pitch_target
        else:
            pitch = pitch_pred * pitch_scale

        pitch_quantized = torch.bucketize(pitch, self.pitch_bins)
        pitch_emb = self.pitch_embedding(pitch_quantized).transpose(1, 2)

        # Energy prediction
        energy_pred = self.energy_predictor(x, x_mask)
        if energy_target is not None:
            energy = energy_target
        else:
            energy = energy_pred * energy_scale

        energy_quantized = torch.bucketize(energy, self.energy_bins)
        energy_emb = self.energy_embedding(energy_quantized).transpose(1, 2)

        # Add pitch and energy
        x = x + pitch_emb + energy_emb

        # Length regulate (expand by duration)
        x = self._length_regulate(x, duration)

        return {
            "output": x,
            "duration_pred": dur_pred,
            "pitch_pred": pitch_pred,
            "energy_pred": energy_pred,
            "duration": duration,
        }

    def _length_regulate(
        self, x: torch.Tensor, duration: torch.Tensor,
    ) -> torch.Tensor:
        """Expand encoder output according to predicted durations.

        Args:
            x: [B, C, T_text]
            duration: [B, T_text] integer durations.

        Returns:
            [B, C, T_mel] expanded output.
        """
        B, C, T = x.shape
        outputs = []
        for b in range(B):
            expanded = torch.repeat_interleave(
                x[b], duration[b].long(), dim=1
            )
            outputs.append(expanded)

        max_len = max(o.shape[1] for o in outputs)
        padded = torch.zeros(B, C, max_len, device=x.device, dtype=x.dtype)
        for b, o in enumerate(outputs):
            padded[b, :, :o.shape[1]] = o

        return padded
