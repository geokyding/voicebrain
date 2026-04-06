"""VITS: Conditional Variational Autoencoder with Adversarial Learning
for End-to-End Text-to-Speech.

Reference: Kim et al., 2021 (https://arxiv.org/abs/2106.06103)

This is the complete VITS model integrating:
- Text Encoder (Transformer)
- Posterior Encoder (WaveNet)
- Normalizing Flow
- HiFi-GAN Decoder
- Duration Predictor
- Monotonic Alignment Search (MAS)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from voiceforge.config.registry import MODEL_REGISTRY
from voiceforge.models.tts.vits.decoder import HiFiGANDecoder
from voiceforge.models.tts.vits.duration_predictor import DurationPredictor
from voiceforge.models.tts.vits.flow import ResidualCouplingBlock
from voiceforge.models.tts.vits.modules import generate_path, sequence_mask
from voiceforge.models.tts.vits.posterior_encoder import PosteriorEncoder
from voiceforge.models.tts.vits.text_encoder import TextEncoder
from voiceforge.text.symbols import NUM_SYMBOLS


def _monotonic_alignment_search(
    log_p: torch.Tensor,
    x_mask: torch.Tensor,
    y_mask: torch.Tensor,
) -> torch.Tensor:
    """Monotonic Alignment Search (MAS) via dynamic programming.

    Finds the optimal monotonic alignment between text and mel frames.

    Args:
        log_p: [B, T_text, T_mel] log-probability of alignment.
        x_mask: [B, 1, T_text]
        y_mask: [B, 1, T_mel]

    Returns:
        [B, T_text, T_mel] hard alignment path.
    """
    B, T_text, T_mel = log_p.shape
    path = torch.zeros_like(log_p)

    for b in range(B):
        t_x = int(x_mask[b, 0].sum().item())
        t_y = int(y_mask[b, 0].sum().item())

        if t_x == 0 or t_y == 0:
            continue

        neg_inf = -1e9
        Q = torch.full((t_x, t_y), neg_inf, device=log_p.device)
        Q[0, 0] = log_p[b, 0, 0]

        for j in range(1, t_y):
            Q[0, j] = Q[0, j - 1] + log_p[b, 0, j]

        for i in range(1, t_x):
            for j in range(i, t_y):
                Q[i, j] = log_p[b, i, j] + max(
                    Q[i - 1, j - 1] if j > 0 else neg_inf,
                    Q[i, j - 1],
                )

        # Backtrack
        i, j = t_x - 1, t_y - 1
        path[b, i, j] = 1
        while i > 0 or j > 0:
            if i == 0:
                j -= 1
            elif j == 0:
                i -= 1
            else:
                if Q[i - 1, j - 1] >= Q[i, j - 1]:
                    i -= 1
                    j -= 1
                else:
                    j -= 1
            if i >= 0 and j >= 0:
                path[b, i, j] = 1

    return path


@MODEL_REGISTRY.register("vits")
class VITS(nn.Module):
    """VITS end-to-end TTS model.

    Args:
        n_vocab: Phoneme vocabulary size.
        inter_channels: Latent channel dimension.
        hidden_channels: Transformer / WaveNet hidden channels.
        filter_channels: Transformer FFN channels.
        n_heads: Transformer attention heads.
        n_layers: Transformer layers.
        kernel_size: Transformer FFN kernel size.
        p_dropout: Dropout rate.
        n_speakers: Number of speaker embeddings (0 = use external encoder).
        gin_channels: Speaker conditioning dimension.
        use_speaker_encoder: Use external speaker encoder embeddings.
        spec_channels: Linear spectrogram channels (n_fft//2+1).
        n_flow_layers: Number of flow coupling layers.
        upsample_rates: HiFi-GAN upsampling rates.
        upsample_initial_channel: HiFi-GAN initial channels.
        upsample_kernel_sizes: HiFi-GAN transposed conv kernels.
        resblock_kernel_sizes: HiFi-GAN MRF kernel sizes.
        resblock_dilation_sizes: HiFi-GAN MRF dilation sizes.
    """

    def __init__(
        self,
        n_vocab: int = NUM_SYMBOLS,
        inter_channels: int = 192,
        hidden_channels: int = 192,
        filter_channels: int = 768,
        n_heads: int = 2,
        n_layers: int = 6,
        kernel_size: int = 3,
        p_dropout: float = 0.1,
        n_speakers: int = 0,
        gin_channels: int = 256,
        use_speaker_encoder: bool = True,
        spec_channels: int = 513,
        n_flow_layers: int = 4,
        upsample_rates: list[int] | None = None,
        upsample_initial_channel: int = 512,
        upsample_kernel_sizes: list[int] | None = None,
        resblock_kernel_sizes: list[int] | None = None,
        resblock_dilation_sizes: list[list[int]] | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.n_speakers = n_speakers
        self.gin_channels = gin_channels
        self.use_speaker_encoder = use_speaker_encoder

        # Text Encoder
        self.text_encoder = TextEncoder(
            n_vocab, inter_channels, hidden_channels,
            filter_channels, n_heads, n_layers, kernel_size, p_dropout,
        )

        # Posterior Encoder
        self.posterior_encoder = PosteriorEncoder(
            spec_channels, inter_channels, hidden_channels,
            kernel_size=5, dilation_rate=1, n_layers=16,
            gin_channels=gin_channels,
        )

        # Flow
        self.flow = ResidualCouplingBlock(
            inter_channels, hidden_channels,
            kernel_size=5, dilation_rate=1, n_layers=4,
            n_flows=n_flow_layers, gin_channels=gin_channels,
        )

        # Decoder (HiFi-GAN)
        self.decoder = HiFiGANDecoder(
            initial_channel=inter_channels,
            upsample_rates=upsample_rates,
            upsample_initial_channel=upsample_initial_channel,
            upsample_kernel_sizes=upsample_kernel_sizes,
            resblock_kernel_sizes=resblock_kernel_sizes,
            resblock_dilation_sizes=resblock_dilation_sizes,
            gin_channels=gin_channels,
        )

        # Duration Predictor
        self.duration_predictor = DurationPredictor(
            hidden_channels, 256, 3, 2, 0.5,
            gin_channels=gin_channels,
        )

        # Speaker embedding
        if n_speakers > 0:
            self.speaker_emb = nn.Embedding(n_speakers, gin_channels)
        elif use_speaker_encoder:
            self.speaker_proj = nn.Linear(256, gin_channels)

    def _get_speaker_embedding(
        self,
        speaker_id: Optional[torch.Tensor] = None,
        speaker_embed: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Get speaker conditioning tensor [B, gin_channels, 1]."""
        if self.n_speakers > 0 and speaker_id is not None:
            g = self.speaker_emb(speaker_id).unsqueeze(-1)
        elif self.use_speaker_encoder and speaker_embed is not None:
            g = self.speaker_proj(speaker_embed).unsqueeze(-1)
        else:
            g = None
        return g

    def forward(
        self,
        text: torch.Tensor,
        text_lengths: torch.Tensor,
        spec: torch.Tensor,
        spec_lengths: torch.Tensor,
        speaker_id: Optional[torch.Tensor] = None,
        speaker_embed: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Training forward pass.

        Args:
            text: [B, T_text] phoneme IDs.
            text_lengths: [B] text lengths.
            spec: [B, spec_channels, T_mel] linear spectrogram.
            spec_lengths: [B] spectrogram lengths.
            speaker_id: [B] speaker IDs (if using embedding table).
            speaker_embed: [B, 256] external speaker embeddings.

        Returns:
            Dict containing all values needed for loss computation.
        """
        g = self._get_speaker_embedding(speaker_id, speaker_embed)

        # Text encoder -> prior distribution
        x, m_p, logs_p, x_mask = self.text_encoder(text, text_lengths)

        # Posterior encoder -> posterior distribution
        z, m_q, logs_q, y_mask = self.posterior_encoder(spec, spec_lengths, g=g)

        # Flow: transform posterior z to match prior space
        z_p = self.flow(z, y_mask, g=g)

        # Monotonic Alignment Search
        with torch.no_grad():
            # Compute log-prob of z_p under prior
            s_p_sq = torch.exp(-2 * logs_p)  # [B, C, T_text]
            neg_cent = (
                -0.5 * z_p.shape[1] * torch.log(torch.tensor(2 * 3.14159))
                - torch.sum(logs_p, dim=1, keepdim=True)  # [B, 1, T_text]
            )
            # [B, T_text, T_mel] = matmul of [B, T_text, C] x [B, C, T_mel]
            log_p_z = (
                neg_cent
                - 0.5 * torch.matmul(s_p_sq.transpose(1, 2), z_p ** 2)
                + torch.matmul((m_p * s_p_sq).transpose(1, 2), z_p)
                - 0.5 * torch.sum(m_p ** 2 * s_p_sq, dim=1, keepdim=True)
            )
            # Reshape: [B, T_text, T_mel]
            log_p_z = log_p_z.squeeze(1) if log_p_z.dim() == 4 else log_p_z
            if log_p_z.dim() == 3 and log_p_z.shape[1] == 1:
                # Need to handle the shapes properly
                pass

            # For MAS, need [B, T_text, T_mel]
            attn_mask = x_mask.transpose(1, 2) @ y_mask  # [B, T_text, T_mel]

            # Simple MAS using duration extraction
            # Compute alignment using log-likelihood
            attn = _monotonic_alignment_search(
                log_p_z.detach() * attn_mask,
                x_mask, y_mask,
            )
            attn = attn.detach()

        # Extract durations from alignment
        duration = attn.sum(dim=2)  # [B, T_text]

        # Duration predictor loss target
        log_duration_pred = self.duration_predictor(x.detach(), x_mask, g=g)

        # Expand prior to mel length using alignment
        m_p_expanded = torch.matmul(m_p, attn)  # [B, C, T_mel]
        logs_p_expanded = torch.matmul(logs_p, attn)  # [B, C, T_mel]

        # Random segment for decoder (efficiency)
        z_slice, slice_ids = self._rand_slice(z, spec_lengths)

        # Decode
        wav_hat = self.decoder(z_slice, g=g)

        return {
            "wav_hat": wav_hat,
            "slice_ids": slice_ids,
            "m_p": m_p_expanded,
            "logs_p": logs_p_expanded,
            "m_q": m_q,
            "logs_q": logs_q,
            "z": z,
            "z_p": z_p,
            "y_mask": y_mask,
            "x_mask": x_mask,
            "log_duration_pred": log_duration_pred,
            "duration": duration,
            "attn": attn,
        }

    def _rand_slice(
        self,
        z: torch.Tensor,
        lengths: torch.Tensor,
        segment_size: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Randomly slice latent for efficient decoder training.

        Args:
            z: [B, C, T]
            lengths: [B] actual lengths.
            segment_size: Slice size in frames.

        Returns:
            Tuple of (z_slice [B, C, segment_size], start_ids [B]).
        """
        B, C, T = z.shape
        ids = torch.zeros(B, dtype=torch.long, device=z.device)

        for i in range(B):
            max_start = max(0, int(lengths[i].item()) - segment_size)
            ids[i] = torch.randint(0, max_start + 1, (1,)).item()

        z_slice = torch.zeros(B, C, segment_size, device=z.device, dtype=z.dtype)
        for i in range(B):
            start = ids[i].item()
            end = min(start + segment_size, T)
            actual = end - start
            z_slice[i, :, :actual] = z[i, :, start:end]

        return z_slice, ids

    @torch.no_grad()
    def infer(
        self,
        text: torch.Tensor,
        text_lengths: torch.Tensor,
        speaker_id: Optional[torch.Tensor] = None,
        speaker_embed: Optional[torch.Tensor] = None,
        noise_scale: float = 0.667,
        length_scale: float = 1.0,
        noise_scale_w: float = 0.8,
    ) -> torch.Tensor:
        """Inference: text -> waveform.

        Args:
            text: [B, T] phoneme IDs.
            text_lengths: [B] text lengths.
            speaker_id: Optional speaker ID.
            speaker_embed: Optional external speaker embedding.
            noise_scale: Noise scale for sampling from prior.
            length_scale: Duration scaling factor (>1 = slower).
            noise_scale_w: Noise scale for duration predictor.

        Returns:
            [B, 1, T_wav] generated waveform.
        """
        g = self._get_speaker_embedding(speaker_id, speaker_embed)

        # Text encoder
        x, m_p, logs_p, x_mask = self.text_encoder(text, text_lengths)

        # Predict durations
        log_dur = self.duration_predictor(x, x_mask, g=g)
        dur = torch.exp(log_dur) * x_mask * length_scale
        dur = torch.ceil(dur).long().clamp(min=1)
        dur = dur.squeeze(1)  # [B, T_text]

        # Compute output length
        y_lengths = dur.sum(dim=1)  # [B]
        y_mask = sequence_mask(y_lengths).unsqueeze(1).float()

        # Generate alignment from durations
        attn = generate_path(dur.unsqueeze(1).float(), y_mask)  # [B, T_text, T_mel]

        # Expand prior
        m_p = torch.matmul(m_p, attn)
        logs_p = torch.matmul(logs_p, attn)

        # Sample from prior
        z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale

        # Inverse flow: prior -> latent
        z = self.flow(z_p, y_mask, g=g, reverse=True)

        # Decode to waveform
        wav = self.decoder(z * y_mask, g=g)

        return wav
