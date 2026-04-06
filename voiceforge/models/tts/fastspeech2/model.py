"""FastSpeech2: Non-autoregressive TTS with variance adaptors.

Reference: "FastSpeech 2: Fast and High-Quality End-to-End Text to Speech"
(Ren et al., 2020)

Requires a separate vocoder (HiFi-GAN) for waveform generation.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from voiceforge.config.registry import MODEL_REGISTRY
from voiceforge.models.tts.fastspeech2.variance_adaptor import VarianceAdaptor
from voiceforge.text.symbols import NUM_SYMBOLS


class FFTBlock(nn.Module):
    """Feed-Forward Transformer block for FastSpeech2."""

    def __init__(
        self,
        hidden: int,
        n_heads: int,
        conv_kernel: int = 9,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Conv1d(hidden, hidden * 4, conv_kernel, padding=conv_kernel // 2),
            nn.ReLU(),
            nn.Conv1d(hidden * 4, hidden, conv_kernel, padding=conv_kernel // 2),
        )
        self.norm2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, T, C]
            mask: [B, T] key_padding_mask (True = ignore).
        """
        # Self-attention
        attn_out, _ = self.attn(x, x, x, key_padding_mask=mask)
        x = self.norm1(x + self.drop(attn_out))
        # FFN
        ffn_out = self.ffn(x.transpose(1, 2)).transpose(1, 2)
        x = self.norm2(x + self.drop(ffn_out))
        return x


@MODEL_REGISTRY.register("fastspeech2")
class FastSpeech2(nn.Module):
    """FastSpeech2 TTS model.

    Non-autoregressive text-to-mel model with explicit duration,
    pitch, and energy prediction. Requires external vocoder.

    Args:
        n_vocab: Phoneme vocabulary size.
        encoder_hidden: Encoder hidden dim.
        encoder_layers: Number of encoder FFT blocks.
        encoder_heads: Encoder attention heads.
        encoder_conv_kernel: Encoder FFN conv kernel size.
        encoder_dropout: Encoder dropout rate.
        decoder_hidden: Decoder hidden dim.
        decoder_layers: Number of decoder FFT blocks.
        decoder_heads: Decoder attention heads.
        decoder_conv_kernel: Decoder FFN conv kernel size.
        decoder_dropout: Decoder dropout rate.
        n_mels: Output mel channels.
        n_speakers: Number of speakers (0 = external encoder).
        gin_channels: Speaker conditioning dim.
    """

    def __init__(
        self,
        n_vocab: int = NUM_SYMBOLS,
        encoder_hidden: int = 256,
        encoder_layers: int = 4,
        encoder_heads: int = 2,
        encoder_conv_kernel: int = 9,
        encoder_dropout: float = 0.2,
        decoder_hidden: int = 256,
        decoder_layers: int = 4,
        decoder_heads: int = 2,
        decoder_conv_kernel: int = 9,
        decoder_dropout: float = 0.2,
        n_mels: int = 80,
        n_speakers: int = 0,
        gin_channels: int = 256,
        use_speaker_encoder: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()

        # Phoneme embedding
        self.embedding = nn.Embedding(n_vocab, encoder_hidden)
        self.pos_enc = PositionalEncoding(encoder_hidden)

        # Encoder
        self.encoder = nn.ModuleList([
            FFTBlock(encoder_hidden, encoder_heads, encoder_conv_kernel, encoder_dropout)
            for _ in range(encoder_layers)
        ])

        # Variance Adaptor
        self.variance_adaptor = VarianceAdaptor(
            hidden_channels=encoder_hidden,
        )

        # Decoder
        self.decoder = nn.ModuleList([
            FFTBlock(decoder_hidden, decoder_heads, decoder_conv_kernel, decoder_dropout)
            for _ in range(decoder_layers)
        ])

        # Mel output
        self.mel_linear = nn.Linear(decoder_hidden, n_mels)

        # Speaker conditioning
        if n_speakers > 0:
            self.speaker_emb = nn.Embedding(n_speakers, gin_channels)
        elif use_speaker_encoder:
            self.speaker_proj = nn.Linear(256, gin_channels)
        self.speaker_fc = nn.Linear(gin_channels, encoder_hidden)

    def forward(
        self,
        text: torch.Tensor,
        text_lengths: torch.Tensor,
        mel_target: Optional[torch.Tensor] = None,
        duration_target: Optional[torch.Tensor] = None,
        pitch_target: Optional[torch.Tensor] = None,
        energy_target: Optional[torch.Tensor] = None,
        speaker_id: Optional[torch.Tensor] = None,
        speaker_embed: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            text: [B, T_text] phoneme IDs.
            text_lengths: [B] text lengths.
            mel_target: [B, n_mels, T_mel] target mel (training).
            duration_target: [B, T_text] target durations (training).
            pitch_target: [B, T_text] target pitch (training).
            energy_target: [B, T_text] target energy (training).
            speaker_id: [B] speaker IDs.
            speaker_embed: [B, 256] external speaker embeddings.

        Returns:
            Dict with mel_pred and variance predictions.
        """
        from voiceforge.models.tts.vits.modules import sequence_mask

        # Text mask
        x_mask = sequence_mask(text_lengths, text.shape[1])  # [B, T]
        key_pad_mask = ~x_mask  # True where padded

        # Encoder
        x = self.embedding(text)  # [B, T, C]
        x = self.pos_enc(x)

        # Add speaker conditioning
        g = self._get_speaker(speaker_id, speaker_embed)
        if g is not None:
            x = x + self.speaker_fc(g).unsqueeze(1)

        for layer in self.encoder:
            x = layer(x, mask=key_pad_mask)

        # Variance adaptor
        x_enc = x.transpose(1, 2)  # [B, C, T]
        x_mask_3d = x_mask.unsqueeze(1).float()

        va_out = self.variance_adaptor(
            x_enc, x_mask_3d,
            duration_target=duration_target,
            pitch_target=pitch_target,
            energy_target=energy_target,
        )

        x = va_out["output"].transpose(1, 2)  # [B, T_mel, C]

        # Decoder
        for layer in self.decoder:
            x = layer(x)

        mel_pred = self.mel_linear(x).transpose(1, 2)  # [B, n_mels, T_mel]

        return {
            "mel_pred": mel_pred,
            "duration_pred": va_out["duration_pred"],
            "pitch_pred": va_out["pitch_pred"],
            "energy_pred": va_out["energy_pred"],
        }

    def _get_speaker(
        self,
        speaker_id: Optional[torch.Tensor],
        speaker_embed: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if hasattr(self, "speaker_emb") and speaker_id is not None:
            return self.speaker_emb(speaker_id)
        if hasattr(self, "speaker_proj") and speaker_embed is not None:
            return self.speaker_proj(speaker_embed)
        return None

    @torch.no_grad()
    def infer(
        self,
        text: torch.Tensor,
        text_lengths: torch.Tensor,
        speaker_id: Optional[torch.Tensor] = None,
        speaker_embed: Optional[torch.Tensor] = None,
        duration_scale: float = 1.0,
        pitch_scale: float = 1.0,
        energy_scale: float = 1.0,
    ) -> torch.Tensor:
        """Inference: text -> mel spectrogram.

        Returns:
            [B, n_mels, T_mel] predicted mel (requires vocoder for waveform).
        """
        return self.forward(
            text, text_lengths,
            speaker_id=speaker_id, speaker_embed=speaker_embed,
        )["mel_pred"]


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.shape[1]]
