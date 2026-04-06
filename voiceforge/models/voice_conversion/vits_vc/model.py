"""VITS-based Voice Conversion model.

Reuses VITS Posterior Encoder + Flow + Decoder for voice conversion.
Bypasses the Text Encoder -- extracts content from source audio directly
via the Posterior Encoder, then decodes with target speaker conditioning.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from voiceforge.config.registry import MODEL_REGISTRY
from voiceforge.models.tts.vits.decoder import HiFiGANDecoder
from voiceforge.models.tts.vits.flow import ResidualCouplingBlock
from voiceforge.models.tts.vits.posterior_encoder import PosteriorEncoder


@MODEL_REGISTRY.register("vits_vc")
class VITSVC(nn.Module):
    """VITS-based voice conversion model.

    Uses the posterior encoder to extract content representations
    from source audio, applies the normalizing flow to transform
    the latent space, and decodes with target speaker conditioning.

    Args:
        spec_channels: Input spectrogram channels.
        inter_channels: Latent dimension.
        hidden_channels: Hidden dimension for WaveNet.
        gin_channels: Speaker conditioning dimension.
        n_flow_layers: Number of flow coupling layers.
        upsample_rates: HiFi-GAN upsampling rates.
        upsample_initial_channel: HiFi-GAN initial channels.
        upsample_kernel_sizes: HiFi-GAN kernel sizes.
        resblock_kernel_sizes: HiFi-GAN MRF kernel sizes.
        resblock_dilation_sizes: HiFi-GAN MRF dilations.
    """

    def __init__(
        self,
        spec_channels: int = 513,
        inter_channels: int = 192,
        hidden_channels: int = 192,
        gin_channels: int = 256,
        n_flow_layers: int = 4,
        upsample_rates: list[int] | None = None,
        upsample_initial_channel: int = 512,
        upsample_kernel_sizes: list[int] | None = None,
        resblock_kernel_sizes: list[int] | None = None,
        resblock_dilation_sizes: list[list[int]] | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.gin_channels = gin_channels

        # Posterior Encoder (extracts content from source)
        self.posterior_encoder = PosteriorEncoder(
            spec_channels, inter_channels, hidden_channels,
            kernel_size=5, dilation_rate=1, n_layers=16,
            gin_channels=gin_channels,
        )

        # Flow (disentangles content from speaker)
        self.flow = ResidualCouplingBlock(
            inter_channels, hidden_channels,
            kernel_size=5, dilation_rate=1, n_layers=4,
            n_flows=n_flow_layers, gin_channels=gin_channels,
        )

        # Decoder (generates waveform)
        self.decoder = HiFiGANDecoder(
            initial_channel=inter_channels,
            upsample_rates=upsample_rates,
            upsample_initial_channel=upsample_initial_channel,
            upsample_kernel_sizes=upsample_kernel_sizes,
            resblock_kernel_sizes=resblock_kernel_sizes,
            resblock_dilation_sizes=resblock_dilation_sizes,
            gin_channels=gin_channels,
        )

        # Speaker projection
        self.speaker_proj = nn.Linear(256, gin_channels)

    def forward(
        self,
        spec: torch.Tensor,
        spec_lengths: torch.Tensor,
        src_speaker_embed: torch.Tensor,
        tgt_speaker_embed: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Training forward: encode with source speaker, decode with target.

        Args:
            spec: [B, spec_channels, T] source spectrogram.
            spec_lengths: [B] lengths.
            src_speaker_embed: [B, 256] source speaker embedding.
            tgt_speaker_embed: [B, 256] target speaker embedding.

        Returns:
            Dict with wav_hat, z, m_q, logs_q, y_mask.
        """
        g_src = self.speaker_proj(src_speaker_embed).unsqueeze(-1)
        g_tgt = self.speaker_proj(tgt_speaker_embed).unsqueeze(-1)

        # Encode source with source speaker conditioning
        z, m_q, logs_q, y_mask = self.posterior_encoder(spec, spec_lengths, g=g_src)

        # Transform to prior space (remove source speaker info)
        z_p = self.flow(z, y_mask, g=g_src)

        # Transform back from prior with target speaker
        z_tgt = self.flow(z_p, y_mask, g=g_tgt, reverse=True)

        # Decode with target speaker
        wav_hat = self.decoder(z_tgt * y_mask, g=g_tgt)

        return {
            "wav_hat": wav_hat,
            "z": z,
            "m_q": m_q,
            "logs_q": logs_q,
            "y_mask": y_mask,
        }

    @torch.no_grad()
    def convert(
        self,
        spec: torch.Tensor,
        spec_lengths: torch.Tensor,
        src_speaker_embed: torch.Tensor,
        tgt_speaker_embed: torch.Tensor,
    ) -> torch.Tensor:
        """Inference: convert source audio to target speaker voice.

        Returns:
            [B, 1, T_wav] converted waveform.
        """
        g_src = self.speaker_proj(src_speaker_embed).unsqueeze(-1)
        g_tgt = self.speaker_proj(tgt_speaker_embed).unsqueeze(-1)

        z, _, _, y_mask = self.posterior_encoder(spec, spec_lengths, g=g_src)
        z_p = self.flow(z, y_mask, g=g_src)
        z_tgt = self.flow(z_p, y_mask, g=g_tgt, reverse=True)
        wav = self.decoder(z_tgt * y_mask, g=g_tgt)

        return wav

    @classmethod
    def from_vits(cls, vits_model, **kwargs) -> "VITSVC":
        """Initialize from a pretrained VITS TTS model.

        Copies the posterior encoder, flow, and decoder weights.
        """
        model = cls(**kwargs)
        model.posterior_encoder.load_state_dict(
            vits_model.posterior_encoder.state_dict()
        )
        model.flow.load_state_dict(vits_model.flow.state_dict())
        model.decoder.load_state_dict(vits_model.decoder.state_dict())
        return model
