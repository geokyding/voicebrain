"""AutoVC: Autoencoder-based Voice Conversion with information bottleneck.

Reference: "AutoVC: Zero-Shot Voice Style Transfer with Only Autoencoder Loss"
(Qian et al., 2019)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from voiceforge.config.registry import MODEL_REGISTRY


class ContentEncoder(nn.Module):
    """Content encoder with downsampling bottleneck.

    Extracts speaker-independent content by forcing information
    through a temporal downsampling bottleneck.
    """

    def __init__(
        self,
        n_mels: int = 80,
        hidden_dim: int = 512,
        n_layers: int = 3,
        freq_downsample: int = 32,
        gin_channels: int = 256,
    ) -> None:
        super().__init__()
        self.freq_downsample = freq_downsample

        self.prenet = nn.Sequential(
            nn.Linear(n_mels, hidden_dim),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(
            hidden_dim + gin_channels, hidden_dim,
            num_layers=n_layers, batch_first=True, bidirectional=True,
        )
        self.proj = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(
        self, mel: torch.Tensor, spk_embed: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            mel: [B, n_mels, T] source mel spectrogram.
            spk_embed: [B, gin_channels] source speaker embedding.

        Returns:
            Content code [B, hidden_dim, T//freq_downsample].
        """
        x = mel.transpose(1, 2)  # [B, T, n_mels]
        x = self.prenet(x)  # [B, T, hidden_dim]

        # Expand and concat speaker embedding
        spk = spk_embed.unsqueeze(1).expand(-1, x.shape[1], -1)
        x = torch.cat([x, spk], dim=-1)  # [B, T, hidden_dim + gin]

        self.lstm.flatten_parameters()
        x, _ = self.lstm(x)  # [B, T, 2*hidden_dim]
        x = self.proj(x)  # [B, T, hidden_dim]

        # Temporal downsampling (information bottleneck)
        # Take every freq_downsample-th frame
        x = x[:, ::self.freq_downsample, :]  # [B, T//ds, hidden_dim]

        return x.transpose(1, 2)  # [B, hidden_dim, T']


class Decoder(nn.Module):
    """AutoVC decoder: reconstruct mel from content code + target speaker."""

    def __init__(
        self,
        n_mels: int = 80,
        hidden_dim: int = 512,
        n_layers: int = 3,
        gin_channels: int = 256,
    ) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(
            hidden_dim + gin_channels, hidden_dim,
            num_layers=1, batch_first=True,
        )
        self.lstm2 = nn.LSTM(
            hidden_dim, hidden_dim,
            num_layers=max(1, n_layers - 1), batch_first=True,
        )
        self.proj = nn.Linear(hidden_dim, n_mels)

        # PostNet for refinement
        self.postnet = nn.Sequential(
            nn.Conv1d(n_mels, 512, 5, padding=2),
            nn.BatchNorm1d(512),
            nn.Tanh(),
            nn.Conv1d(512, 512, 5, padding=2),
            nn.BatchNorm1d(512),
            nn.Tanh(),
            nn.Conv1d(512, n_mels, 5, padding=2),
        )

    def forward(
        self, content: torch.Tensor, spk_embed: torch.Tensor, target_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            content: [B, hidden_dim, T'] content code.
            spk_embed: [B, gin_channels] target speaker embedding.
            target_len: Target mel length.

        Returns:
            Tuple of (mel_before_postnet, mel_after_postnet).
        """
        # Upsample content to target length
        content = torch.nn.functional.interpolate(
            content, size=target_len, mode="nearest"
        )
        x = content.transpose(1, 2)  # [B, T, hidden_dim]

        spk = spk_embed.unsqueeze(1).expand(-1, x.shape[1], -1)
        x = torch.cat([x, spk], dim=-1)

        self.lstm1.flatten_parameters()
        x, _ = self.lstm1(x)
        self.lstm2.flatten_parameters()
        x, _ = self.lstm2(x)

        mel_before = self.proj(x).transpose(1, 2)  # [B, n_mels, T]
        mel_after = mel_before + self.postnet(mel_before)

        return mel_before, mel_after


@MODEL_REGISTRY.register("autovc")
class AutoVC(nn.Module):
    """AutoVC voice conversion model.

    Args:
        n_mels: Mel channels.
        encoder_dim: Content encoder hidden dimension.
        decoder_dim: Decoder hidden dimension.
        encoder_layers: Content encoder LSTM layers.
        decoder_layers: Decoder LSTM layers.
        freq_downsample: Temporal downsampling factor (bottleneck).
        gin_channels: Speaker embedding dimension.
    """

    def __init__(
        self,
        n_mels: int = 80,
        encoder_dim: int = 512,
        decoder_dim: int = 512,
        encoder_layers: int = 3,
        decoder_layers: int = 3,
        freq_downsample: int = 32,
        gin_channels: int = 256,
        **kwargs,
    ) -> None:
        super().__init__()
        self.encoder = ContentEncoder(
            n_mels, encoder_dim, encoder_layers, freq_downsample, gin_channels
        )
        self.decoder = Decoder(n_mels, decoder_dim, decoder_layers, gin_channels)

    def forward(
        self,
        src_mel: torch.Tensor,
        src_speaker: torch.Tensor,
        tgt_speaker: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Training forward: reconstruct source mel with target speaker.

        During training, src_speaker == tgt_speaker for self-reconstruction.

        Args:
            src_mel: [B, n_mels, T] source mel.
            src_speaker: [B, D] source speaker embedding.
            tgt_speaker: [B, D] target speaker embedding.

        Returns:
            Dict with mel_before, mel_after, content_code.
        """
        content = self.encoder(src_mel, src_speaker)
        mel_before, mel_after = self.decoder(content, tgt_speaker, src_mel.shape[2])

        return {
            "mel_before": mel_before,
            "mel_after": mel_after,
            "content_code": content,
        }

    @torch.no_grad()
    def convert(
        self,
        src_mel: torch.Tensor,
        src_speaker: torch.Tensor,
        tgt_speaker: torch.Tensor,
    ) -> torch.Tensor:
        """Inference: convert source mel to target speaker.

        Returns:
            [B, n_mels, T] converted mel spectrogram.
        """
        content = self.encoder(src_mel, src_speaker)
        _, mel_after = self.decoder(content, tgt_speaker, src_mel.shape[2])
        return mel_after
