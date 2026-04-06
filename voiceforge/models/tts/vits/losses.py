"""VITS loss functions: KL divergence, reconstruction, discriminator losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def kl_divergence(
    m_q: torch.Tensor,
    logs_q: torch.Tensor,
    m_p: torch.Tensor,
    logs_p: torch.Tensor,
    z_mask: torch.Tensor,
) -> torch.Tensor:
    """KL divergence between two diagonal Gaussians.

    KL(q || p) where q = N(m_q, exp(2*logs_q)), p = N(m_p, exp(2*logs_p)).

    Args:
        m_q: [B, C, T] posterior mean.
        logs_q: [B, C, T] posterior log-std.
        m_p: [B, C, T] prior mean.
        logs_p: [B, C, T] prior log-std.
        z_mask: [B, 1, T] mask.

    Returns:
        Scalar KL loss.
    """
    kl = logs_p - logs_q - 0.5
    kl += 0.5 * ((m_q - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    kl += 0.5 * torch.exp(2.0 * (logs_q - logs_p))
    kl = (kl * z_mask).sum()
    total = z_mask.sum()
    return kl / total.clamp(min=1.0)


def feature_matching_loss(
    fmap_real: list[torch.Tensor],
    fmap_fake: list[torch.Tensor],
) -> torch.Tensor:
    """Feature matching loss between real and fake discriminator feature maps.

    Args:
        fmap_real: List of real feature maps from each discriminator layer.
        fmap_fake: List of fake feature maps.

    Returns:
        Scalar feature matching loss.
    """
    loss = 0.0
    for r, f in zip(fmap_real, fmap_fake):
        loss += F.l1_loss(f, r.detach())
    return loss


def discriminator_loss(
    disc_real_outputs: list[torch.Tensor],
    disc_fake_outputs: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Discriminator loss (hinge or LS-GAN style).

    Args:
        disc_real_outputs: List of discriminator outputs for real audio.
        disc_fake_outputs: List of discriminator outputs for fake audio.

    Returns:
        Tuple of (real_loss, fake_loss).
    """
    real_loss = 0.0
    fake_loss = 0.0
    for dr, df in zip(disc_real_outputs, disc_fake_outputs):
        real_loss += torch.mean((1 - dr) ** 2)
        fake_loss += torch.mean(df ** 2)
    return real_loss, fake_loss


def generator_loss(disc_fake_outputs: list[torch.Tensor]) -> torch.Tensor:
    """Generator adversarial loss."""
    loss = 0.0
    for df in disc_fake_outputs:
        loss += torch.mean((1 - df) ** 2)
    return loss


def mel_reconstruction_loss(
    mel_pred: torch.Tensor,
    mel_target: torch.Tensor,
) -> torch.Tensor:
    """L1 mel-spectrogram reconstruction loss."""
    return F.l1_loss(mel_pred, mel_target)


def duration_loss(
    log_duration_pred: torch.Tensor,
    duration_target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Duration prediction loss (MSE in log domain).

    Args:
        log_duration_pred: [B, 1, T] predicted log-duration.
        duration_target: [B, T] target durations (integer).
        mask: [B, 1, T]

    Returns:
        Scalar duration loss.
    """
    log_target = torch.log(duration_target.float().clamp(min=1.0)).unsqueeze(1)
    loss = F.mse_loss(log_duration_pred * mask, log_target * mask, reduction="sum")
    return loss / mask.sum().clamp(min=1.0)
