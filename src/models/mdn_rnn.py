"""LSTM + Mixture Density Network (MDN-RNN) baseline world model."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.base import StepOutput


@dataclass(frozen=True)
class MDNRNNLossWeights:
    """Configurable weights for auxiliary prediction heads."""

    tile_bce: float = 1.0
    reward_mse: float = 1.0
    done_bce: float = 0.5


class MDNRNN(nn.Module):
    """Ha & Schmidhuber (2018) MDN-RNN over active latent dims with auxiliary heads.

    Architecture:
    - 1-layer LSTM with ``hidden_size=256`` taking ``[z_t, a_t]`` (``D + 3`` dims)
    - 5-component diagonal Gaussian MDN predicting ``p(z_{t+1} | z_<=t, a_<=t)``
    - Linear heads for ``tile_event_{t+1}``, ``reward_{t+1}``, ``done_terminated_{t+1}``
    """

    def __init__(
        self,
        z_dim: int = 12,
        action_dim: int = 3,
        hidden_size: int = 256,
        num_gaussians: int = 5,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.num_gaussians = num_gaussians

        self.lstm = nn.LSTM(
            input_size=z_dim + action_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )

        # Each Gaussian component has 1 mixture logit + D means + D log-sigmas
        mdn_out_dim = num_gaussians * (1 + 2 * z_dim)
        self.mdn_head = nn.Linear(hidden_size, mdn_out_dim)
        self.tile_head = nn.Linear(hidden_size, 1)
        self.reward_head = nn.Linear(hidden_size, 1)
        self.done_head = nn.Linear(hidden_size, 1)

    def init_state(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return zero-initialized ``(h_0, c_0)`` LSTM state."""
        h0 = torch.zeros(1, batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(1, batch_size, self.hidden_size, device=device)
        return h0, c0

    def _parse_heads(
        self, h: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Split LSTM hidden states ``(..., 256)`` into MDN & auxiliary head outputs."""
        lead_shape = h.shape[:-1]
        mdn_raw = self.mdn_head(h).view(*lead_shape, self.num_gaussians, 1 + 2 * self.z_dim)
        pi_logits = mdn_raw[..., 0]
        mu = mdn_raw[..., 1 : 1 + self.z_dim]
        log_sigma = torch.clamp(mdn_raw[..., 1 + self.z_dim :], min=-7.0, max=7.0)

        tile_logit = self.tile_head(h).squeeze(-1)
        reward_pred = self.reward_head(h).squeeze(-1)
        done_logit = self.done_head(h).squeeze(-1)
        return pi_logits, mu, log_sigma, tile_logit, reward_pred, done_logit

    def forward(
        self,
        z_seq: torch.Tensor,
        action_seq: torch.Tensor,
        state: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
    ]:
        """Run sequence forward pass over ``(B, L, D)`` and ``(B, L, 3)``."""
        x = torch.cat([z_seq, action_seq], dim=-1)
        if state is None:
            state = self.init_state(x.shape[0], x.device)
        h, next_state = self.lstm(x, state)
        pi_logits, mu, log_sigma, tile_logit, reward_pred, done_logit = self._parse_heads(h)
        return pi_logits, mu, log_sigma, tile_logit, reward_pred, done_logit, next_state

    @staticmethod
    def mdn_nll(
        pi_logits: torch.Tensor,
        mu: torch.Tensor,
        log_sigma: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Compute mean MDN negative log-likelihood over ``(..., D)`` targets."""
        # target: (..., D) -> (..., 1, D)
        target_exp = target.unsqueeze(-2)
        sigma = torch.exp(log_sigma)
        log_2pi = math.log(2.0 * math.pi)
        # Diagonal Gaussian log density summed over D dims -> (..., K)
        log_gauss = -0.5 * torch.sum(
            log_2pi + 2.0 * log_sigma + ((target_exp - mu) / sigma) ** 2,
            dim=-1,
        )
        log_pi = F.log_softmax(pi_logits, dim=-1)
        log_prob = torch.logsumexp(log_pi + log_gauss, dim=-1)
        return -log_prob.mean()

    @staticmethod
    def sample_mdn(
        pi_logits: torch.Tensor,
        mu: torch.Tensor,
        log_sigma: torch.Tensor,
        tau: float = 1.0,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Sample ``z_next`` with temperature ``tau``.

        Applies temperature as ``pi_logits / tau`` and ``sigma * tau`` so that as
        ``tau -> 0``, categorical selection concentrates on ``argmax(pi_logits)``
        and noise shrinks to zero, converging to the argmax component mean.
        """
        if deterministic or tau <= 1e-6:
            comp_idx = torch.argmax(pi_logits, dim=-1)
            gather_idx = comp_idx.unsqueeze(-1).unsqueeze(-1).expand(*comp_idx.shape, 1, mu.shape[-1])
            chosen_mu = torch.gather(mu, dim=-2, index=gather_idx).squeeze(-2)
            if deterministic or tau <= 0.0:
                return chosen_mu
            chosen_sigma = torch.gather(torch.exp(log_sigma), dim=-2, index=gather_idx).squeeze(-2)
            return chosen_mu + (chosen_sigma * tau) * torch.randn_like(chosen_mu)

        scaled_logits = pi_logits / tau
        probs = F.softmax(scaled_logits, dim=-1)
        # Flatten leading dims for multinomial sampling, then reshape back
        lead_shape = probs.shape[:-1]
        comp_idx = torch.multinomial(probs.reshape(-1, probs.shape[-1]), num_samples=1).view(
            *lead_shape
        )

        gather_idx = comp_idx.unsqueeze(-1).unsqueeze(-1).expand(*lead_shape, 1, mu.shape[-1])
        chosen_mu = torch.gather(mu, dim=-2, index=gather_idx).squeeze(-2)
        chosen_sigma = torch.gather(torch.exp(log_sigma), dim=-2, index=gather_idx).squeeze(-2)
        return chosen_mu + (chosen_sigma * tau) * torch.randn_like(chosen_mu)

    def step(
        self,
        z: torch.Tensor,
        action: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
        tau: float = 1.0,
        deterministic: bool = False,
    ) -> StepOutput:
        """Advance one step in latent space given ``z (B, D)`` and ``action (B, 3)``."""
        pi_logits, mu, log_sigma, tile_logit, reward_pred, done_logit, next_state = self.forward(
            z.unsqueeze(1), action.unsqueeze(1), state=state
        )
        pi_logits = pi_logits.squeeze(1)
        mu = mu.squeeze(1)
        log_sigma = log_sigma.squeeze(1)

        z_next = self.sample_mdn(
            pi_logits, mu, log_sigma, tau=tau, deterministic=deterministic
        )
        return StepOutput(
            z_next=z_next,
            state_next=next_state,
            reward=reward_pred.squeeze(1),
            tile_prob=torch.sigmoid(tile_logit.squeeze(1)),
            done_prob=torch.sigmoid(done_logit.squeeze(1)),
            uncertainty=None,
        )

    def evaluate_sequence(
        self,
        z_seq: torch.Tensor,
        action_seq: torch.Tensor,
        z_target: torch.Tensor,
        tile_target: torch.Tensor,
        reward_target: torch.Tensor,
        done_target: torch.Tensor,
        done_pos_weight: float = 1.0,
        weights: Optional[MDNRNNLossWeights] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute loss breakdown and predictions for a sequence batch."""
        w = weights or MDNRNNLossWeights()
        pi_logits, mu, log_sigma, tile_logit, reward_pred, done_logit, _ = self.forward(
            z_seq, action_seq
        )
        mdn_loss = self.mdn_nll(pi_logits, mu, log_sigma, z_target)
        tile_bce = F.binary_cross_entropy_with_logits(tile_logit, tile_target)
        reward_mse = F.mse_loss(reward_pred, reward_target)

        pos_w = torch.tensor([done_pos_weight], device=done_logit.device, dtype=done_logit.dtype)
        done_bce = F.binary_cross_entropy_with_logits(
            done_logit, done_target, pos_weight=pos_w
        )

        total_loss = (
            mdn_loss
            + w.tile_bce * tile_bce
            + w.reward_mse * reward_mse
            + w.done_bce * done_bce
        )
        return {
            "total_loss": total_loss,
            "mdn_nll": mdn_loss,
            "tile_bce": tile_bce,
            "reward_mse": reward_mse,
            "done_bce": done_bce,
            "tile_prob": torch.sigmoid(tile_logit),
            "done_prob": torch.sigmoid(done_logit),
            "reward_pred": reward_pred,
        }

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def test_temperature_zero_limit() -> None:
    """Unit test: verify tau -> 0 sampling converges to the argmax component mean."""
    torch.manual_seed(0)
    pi_logits = torch.tensor([[0.1, 2.5, -0.4, 1.2, 0.0]])
    mu = torch.randn(1, 5, 12)
    log_sigma = torch.zeros(1, 5, 12)  # sigma = 1.0

    argmax_idx = int(torch.argmax(pi_logits, dim=-1).item())
    expected_mean = mu[0, argmax_idx]

    samples = [
        MDNRNN.sample_mdn(pi_logits, mu, log_sigma, tau=1e-4)[0] for _ in range(50)
    ]
    max_err = max(float(torch.max(torch.abs(s - expected_mean)).item()) for s in samples)
    assert max_err < 1e-3, f"Expected tau->0 to match argmax mean, got max_err={max_err}"

    det = MDNRNN.sample_mdn(pi_logits, mu, log_sigma, tau=0.0, deterministic=True)[0]
    assert torch.allclose(det, expected_mean), "Deterministic sample must equal argmax mean"
    print(f"Temperature tau->0 unit test PASSED (max_err={max_err:.6f})")


if __name__ == "__main__":
    model = MDNRNN(z_dim=12, action_dim=3, hidden_size=256, num_gaussians=5)
    print(f"MDN-RNN total parameters (D=12, H=256, K=5): {model.count_parameters():,}")
    test_temperature_zero_limit()
