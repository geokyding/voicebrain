"""VITS Text Encoder: Transformer-based encoder with relative position encoding."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from voiceforge.models.tts.vits.modules import LayerNorm


class TextEncoder(nn.Module):
    """Transformer-based text encoder for VITS.

    Encodes phoneme sequences into latent distributions (mu, sigma)
    for the prior network.

    Args:
        n_vocab: Vocabulary size (number of phoneme symbols).
        out_channels: Output channels (inter_channels in VITS).
        hidden_channels: Transformer hidden dimension.
        filter_channels: FFN inner dimension.
        n_heads: Number of attention heads.
        n_layers: Number of transformer layers.
        kernel_size: Conv kernel size in FFN.
        p_dropout: Dropout rate.
    """

    def __init__(
        self,
        n_vocab: int,
        out_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int = 3,
        p_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels

        self.emb = nn.Embedding(n_vocab, hidden_channels)
        nn.init.normal_(self.emb.weight, 0.0, hidden_channels ** -0.5)

        self.encoder = TransformerEncoder(
            hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout
        )
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, T] phoneme ID sequence.
            x_lengths: [B] sequence lengths.

        Returns:
            Tuple of (x_encoded, m_p, logs_p, x_mask):
                - x_encoded: [B, hidden, T]
                - m_p: [B, out_channels, T] prior mean
                - logs_p: [B, out_channels, T] prior log-variance
                - x_mask: [B, 1, T]
        """
        from voiceforge.models.tts.vits.modules import sequence_mask

        x_mask = sequence_mask(x_lengths, x.shape[1]).unsqueeze(1).float()  # [B, 1, T]

        x = self.emb(x) * math.sqrt(self.emb.embedding_dim)  # [B, T, C]
        x = x.transpose(1, 2)  # [B, C, T]
        x = self.encoder(x, x_mask)

        stats = self.proj(x) * x_mask  # [B, 2*out, T]
        m_p, logs_p = stats.split(self.out_channels, dim=1)

        return x, m_p, logs_p, x_mask


class TransformerEncoder(nn.Module):
    """Stack of Transformer encoder layers with relative positional encoding."""

    def __init__(
        self,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int = 3,
        p_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(
                TransformerEncoderLayer(
                    hidden_channels, filter_channels, n_heads, kernel_size, p_dropout
                )
            )

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, x_mask)
        return x


class TransformerEncoderLayer(nn.Module):
    """Single transformer encoder layer: self-attention + FFN."""

    def __init__(
        self,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        kernel_size: int = 3,
        p_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(hidden_channels, n_heads, p_dropout)
        self.norm1 = LayerNorm(hidden_channels)
        self.ffn = FFN(hidden_channels, filter_channels, kernel_size, p_dropout)
        self.norm2 = LayerNorm(hidden_channels)
        self.drop = nn.Dropout(p_dropout)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        # Self-attention with residual
        attn_out = self.attn(x, x, x_mask)
        x = self.norm1(x + self.drop(attn_out))
        # FFN with residual
        ffn_out = self.ffn(x, x_mask)
        x = self.norm2(x + self.drop(ffn_out))
        return x * x_mask


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention."""

    def __init__(self, channels: int, n_heads: int, p_dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = channels // n_heads

        self.q_proj = nn.Conv1d(channels, channels, 1)
        self.k_proj = nn.Conv1d(channels, channels, 1)
        self.v_proj = nn.Conv1d(channels, channels, 1)
        self.out_proj = nn.Conv1d(channels, channels, 1)
        self.drop = nn.Dropout(p_dropout)

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            query, key: [B, C, T]
            mask: [B, 1, T]
        """
        B, C, T = query.shape

        q = self.q_proj(query).view(B, self.n_heads, self.head_dim, T)
        k = self.k_proj(key).view(B, self.n_heads, self.head_dim, T)
        v = self.v_proj(key).view(B, self.n_heads, self.head_dim, T)

        # Attention scores
        scores = torch.matmul(q.transpose(-2, -1), k) / math.sqrt(self.head_dim)
        # scores: [B, heads, T_q, T_k]

        # Apply mask
        attn_mask = mask.unsqueeze(1)  # [B, 1, 1, T]
        scores = scores.masked_fill(attn_mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.drop(attn)

        out = torch.matmul(attn, v.transpose(-2, -1))  # [B, heads, T, head_dim]
        out = out.transpose(-2, -1).contiguous().view(B, C, T)

        return self.out_proj(out)


class FFN(nn.Module):
    """Position-wise Feed-Forward Network with convolutions."""

    def __init__(
        self,
        hidden_channels: int,
        filter_channels: int,
        kernel_size: int = 3,
        p_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_channels, filter_channels, kernel_size,
                               padding=kernel_size // 2)
        self.conv2 = nn.Conv1d(filter_channels, hidden_channels, kernel_size,
                               padding=kernel_size // 2)
        self.drop = nn.Dropout(p_dropout)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x * x_mask)
        x = F.gelu(x)
        x = self.drop(x)
        x = self.conv2(x * x_mask)
        return x * x_mask
