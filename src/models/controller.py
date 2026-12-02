"""Compact linear-squashed controller a = squash(W [z_t, h_t] + b) for World Models."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class LinearController(nn.Module):
    """Linear policy mapping concatenated [z_t, h_t] -> [steer, gas, brake]."""

    def __init__(self, z_dim: int = 12, hidden_size: int = 256, action_dim: int = 3) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.in_dim = z_dim + hidden_size
        self.linear = nn.Linear(self.in_dim, action_dim)

    @staticmethod
    def squash(raw: torch.Tensor) -> torch.Tensor:
        """Apply CarRacing bounds: steer=tanh, gas=sigmoid, brake=sigmoid."""
        steer = torch.tanh(raw[..., 0:1])
        gas_brake = torch.sigmoid(raw[..., 1:3])
        return torch.cat([steer, gas_brake], dim=-1)

    def forward(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Compute squashed action for ``z (..., z_dim)`` and ``h (..., hidden_size)``."""
        x = torch.cat([z, h], dim=-1)
        return self.squash(self.linear(x))

    def count_parameters(self) -> int:
        """Return total parameter count (expected (12+256)*3 + 3 = 807)."""
        return sum(p.numel() for p in self.parameters())

    def set_flat_params(self, flat: np.ndarray) -> None:
        """Load a 1D NumPy parameter vector into ``self.linear``."""
        expected = self.count_parameters()
        if len(flat) != expected:
            raise ValueError(f"Expected {expected} params, got {len(flat)}.")
        w_size = self.action_dim * self.in_dim
        w = torch.from_numpy(flat[:w_size].reshape(self.action_dim, self.in_dim)).float()
        b = torch.from_numpy(flat[w_size:]).float()
        with torch.no_grad():
            self.linear.weight.copy_(w.to(self.linear.weight.device))
            self.linear.bias.copy_(b.to(self.linear.bias.device))

    def get_flat_params(self) -> np.ndarray:
        """Return flattened 1D float64 NumPy vector for CMA-ES."""
        w = self.linear.weight.detach().cpu().numpy().ravel()
        b = self.linear.bias.detach().cpu().numpy().ravel()
        return np.concatenate([w, b], axis=0).astype(np.float64)

    @staticmethod
    def batched_forward(
        flat_pop: np.ndarray,
        z: torch.Tensor,
        h: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate ``P`` candidates in parallel on ``z (P, R, D)`` and ``h (P, R, H)``.

        Args:
            flat_pop: ``(P, num_params)`` array of candidate parameter vectors.
            z: ``(P, R, D)`` active latent tensor on device.
            h: ``(P, R, H)`` hidden-state tensor on device.

        Returns:
            Squashed actions of shape ``(P, R, 3)`` on ``z.device``.
        """
        p_size = flat_pop.shape[0]
        in_dim = z.shape[-1] + h.shape[-1]
        w_size = 3 * in_dim
        pop_t = torch.from_numpy(np.asarray(flat_pop, dtype=np.float32)).to(z.device)
        w_all = pop_t[:, :w_size].view(p_size, 3, in_dim)
        b_all = pop_t[:, w_size:]  # (P, 3)

        x = torch.cat([z, h], dim=-1)  # (P, R, in_dim)
        raw = torch.einsum("prd,pod->pro", x, w_all) + b_all.unsqueeze(1)
        return LinearController.squash(raw)


if __name__ == "__main__":
    ctrl = LinearController(z_dim=12, hidden_size=256, action_dim=3)
    print(f"LinearController total parameters: {ctrl.count_parameters()}")
