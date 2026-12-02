"""Model-agnostic dynamics interface shared across LSTM-MDN and future Neural CDE models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol

import torch


@dataclass
class StepOutput:
    """Single-step output returned by any world-model dynamics module."""

    z_next: torch.Tensor
    state_next: Any
    reward: torch.Tensor
    tile_prob: torch.Tensor
    done_prob: torch.Tensor
    uncertainty: Optional[torch.Tensor] = None


class DynamicsModel(Protocol):
    """Protocol for world-model dynamics evaluated by eval_dynamics.py and DreamEnv."""

    z_dim: int
    action_dim: int

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        """Return initial hidden/solver state for a batch of rollouts."""
        ...

    def step(
        self,
        z: torch.Tensor,
        action: torch.Tensor,
        state: Any,
        tau: float = 1.0,
        deterministic: bool = False,
    ) -> StepOutput:
        """Advance one step in latent space given current z and action."""
        ...

    def evaluate_sequence(
        self,
        z_seq: torch.Tensor,
        action_seq: torch.Tensor,
        z_target: torch.Tensor,
        tile_target: torch.Tensor,
        reward_target: torch.Tensor,
        done_target: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute one-step losses and predictions over a batch of real sequences."""
        ...
