"""Conv-VAE architecture following Ha & Schmidhuber (2018) World Models."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def resolve_device(preferred: Optional[str] = None) -> torch.device:
    """Select preferred device, defaulting to Apple MPS if available else CPU."""
    if preferred is not None and preferred != "auto":
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ConvVAE(nn.Module):
    """Convolutional Variational Autoencoder for 64x64x3 RGB frames (z=32)."""

    def __init__(self, z_dim: int = 32, img_channels: int = 3) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.img_channels = img_channels

        # Encoder: 64x64 -> 31x31 -> 14x14 -> 6x6 -> 2x2 (1024 features)
        self.encoder = nn.Sequential(
            nn.Conv2d(img_channels, 32, kernel_size=4, stride=2, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=0),
            nn.ReLU(inplace=True),
        )

        self.enc_flat_dim = 256 * 2 * 2  # 1024
        self.fc_mu = nn.Linear(self.enc_flat_dim, z_dim)
        self.fc_logvar = nn.Linear(self.enc_flat_dim, z_dim)

        # Decoder: z -> 1024 (1x1) -> 5x5 -> 13x13 -> 30x30 -> 64x64
        self.fc_dec = nn.Linear(z_dim, self.enc_flat_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(self.enc_flat_dim, 128, kernel_size=5, stride=2, padding=0),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=5, stride=2, padding=0),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=6, stride=2, padding=0),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, img_channels, kernel_size=6, stride=2, padding=0),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``(B, 3, 64, 64)`` image tensor into ``(mu, logvar)``."""
        h = self.encoder(x)
        h = torch.flatten(h, start_dim=1)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample ``z = mu + eps * std`` using the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent ``(B, z_dim)`` into reconstructed ``(B, 3, 64, 64)`` in [0, 1]."""
        h = self.fc_dec(z).view(-1, self.enc_flat_dim, 1, 1)
        return self.decoder(h)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run full encode -> reparameterize -> decode pass."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
    free_bits: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute batch-mean summed squared-error recon loss + beta-weighted KL loss.

    Args:
        recon: Reconstructed images ``(B, C, H, W)``.
        target: Ground-truth images ``(B, C, H, W)``.
        mu: Latent means ``(B, Z)``.
        logvar: Latent log-variances ``(B, Z)``.
        beta: KL weighting coefficient (default 1.0).
        free_bits: Optional per-dimension KL floor in nats (0.0 disables free bits).

    Returns:
        ``(total_loss, recon_loss, kl_loss)`` as scalar tensors.
    """
    # Sum squared error over C, H, W per sample, then average across the batch
    recon_loss = F.mse_loss(recon, target, reduction="none").sum(dim=(1, 2, 3)).mean()

    # Analytical KL(q(z|x) || N(0, I)) per latent dimension
    kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
    if free_bits > 0.0:
        kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
    kl_loss = kl_per_dim.sum(dim=1).mean()

    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss


if __name__ == "__main__":
    dev = resolve_device()
    model = ConvVAE(z_dim=32).to(dev)
    dummy = torch.zeros(2, 3, 64, 64, device=dev)
    out, mu_out, lv_out = model(dummy)
    print(f"Device: {dev}")
    print(f"Total parameters: {model.count_parameters():,}")
    print(f"Output shapes: recon={tuple(out.shape)}, mu={tuple(mu_out.shape)}, logvar={tuple(lv_out.shape)}")
