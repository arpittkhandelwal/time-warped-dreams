"""Gym-like DreamEnv wrapper around a learned world model plus rollout sanity checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.collect_data import SmoothedRandomPolicy
from src.data.latent_seq import EpisodeLatents, load_active_dims, load_split_episodes
from src.models.base import DynamicsModel
from src.models.mdn_rnn import MDNRNN
from src.models.vae import ConvVAE, resolve_device
from src.utils import ensure_dir, resolve_path, set_seed, setup_logger


class DreamEnv:
    """Learned dream-environment wrapper compatible with gym-like RL loops."""

    def __init__(
        self,
        model: DynamicsModel,
        train_episodes: list[EpisodeLatents],
        tau: float = 1.0,
        max_steps: int = 1000,
        done_threshold: float = 0.5,
        context_steps: int = 10,
        seed: int = 0,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.train_episodes = [
            ep for ep in train_episodes if len(ep.mu) > context_steps
        ]
        if not self.train_episodes:
            raise ValueError("No train episodes long enough for context_steps.")

        self.tau = float(tau)
        self.max_steps = int(max_steps)
        self.done_threshold = float(done_threshold)
        self.context_steps = int(context_steps)
        self.device = device or next(model.parameters()).device  # type: ignore[arg-type]
        self.rng = np.random.default_rng(seed)

        self._z: Optional[torch.Tensor] = None  # (1, D)
        self._state: Any = None
        self.steps = 0

    @property
    def hidden_state(self) -> torch.Tensor:
        """Expose current hidden state vector ``h`` (shape ``(H,)``) for the controller."""
        if self._state is None:
            raise RuntimeError("DreamEnv must be reset() before accessing hidden_state.")
        if isinstance(self._state, tuple):
            return self._state[0].squeeze(0).squeeze(0)
        return self._state.squeeze(0)

    def reset(
        self, seed: Optional[int] = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Sample a real TRAIN start slice, warm up hidden state, and return z_0."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        ep_idx = int(self.rng.integers(0, len(self.train_episodes)))
        ep = self.train_episodes[ep_idx]
        max_start = len(ep.mu) - (self.context_steps + 1)
        start = int(self.rng.integers(0, max_start + 1)) if max_start > 0 else 0

        self._state = self.model.init_state(batch_size=1, device=self.device)
        with torch.no_grad():
            for t in range(start, start + self.context_steps):
                eps = self.rng.standard_normal(size=ep.mu[t].shape).astype(np.float32)
                z_ctx = torch.from_numpy(ep.mu[t] + ep.std[t] * eps).unsqueeze(0).to(
                    self.device
                )
                a_ctx = torch.from_numpy(ep.actions[t]).unsqueeze(0).to(self.device)
                out = self.model.step(z_ctx, a_ctx, self._state, tau=self.tau)
                self._state = out.state_next

            t0 = start + self.context_steps
            eps0 = self.rng.standard_normal(size=ep.mu[t0].shape).astype(np.float32)
            self._z = torch.from_numpy(ep.mu[t0] + ep.std[t0] * eps0).unsqueeze(0).to(
                self.device
            )

        self.steps = 0
        z_np = self._z.squeeze(0).cpu().numpy()
        info = {
            "episode_id": ep.episode_id,
            "start_step": start,
            "hidden_state": self.hidden_state.detach().cpu().numpy(),
        }
        return z_np, info

    def step(
        self, action: np.ndarray | torch.Tensor
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance one dream step inside the learned model."""
        if self._z is None or self._state is None:
            raise RuntimeError("Call reset() before step().")

        if isinstance(action, np.ndarray):
            a_t = torch.from_numpy(action.astype(np.float32, copy=False)).to(self.device)
        else:
            a_t = action.to(self.device, dtype=torch.float32)
        if a_t.ndim == 1:
            a_t = a_t.unsqueeze(0)

        with torch.no_grad():
            out = self.model.step(self._z, a_t, self._state, tau=self.tau)

        self._z = out.z_next
        self._state = out.state_next
        self.steps += 1

        reward = float(out.reward.item())
        done_prob = float(out.done_prob.item())
        tile_prob = float(out.tile_prob.item())
        terminated = bool(done_prob >= self.done_threshold)
        truncated = bool(self.steps >= self.max_steps)

        z_np = self._z.squeeze(0).cpu().numpy()
        info = {
            "hidden_state": self.hidden_state.detach().cpu().numpy(),
            "tile_prob": tile_prob,
            "done_prob": done_prob,
        }
        if out.uncertainty is not None:
            info["uncertainty"] = float(out.uncertainty.item())

        return z_np, reward, terminated, truncated, info


def decode_active_latents(
    vae: ConvVAE,
    z_active: np.ndarray,
    active_dims: list[int],
    device: torch.device,
) -> np.ndarray:
    """Embed active dims ``(N, D)`` into 32-D zero-padded latents and decode to RGB."""
    z_full = torch.zeros((len(z_active), vae.z_dim), dtype=torch.float32, device=device)
    z_full[:, active_dims] = torch.from_numpy(z_active).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        imgs = vae.decode(z_full).cpu().permute(0, 2, 3, 1).numpy()
    return np.clip(imgs, 0.0, 1.0)


def save_filmstrip(
    vae: ConvVAE,
    trajectories: list[np.ndarray],
    active_dims: list[int],
    device: torch.device,
    out_path: Path,
    tau: float,
) -> None:
    """Save a 3-dream x 8-frame decoded filmstrip PNG."""
    fig, axes = plt.subplots(len(trajectories), 8, figsize=(16.0, 6.2))
    for row_idx, traj in enumerate(trajectories):
        frame_indices = np.linspace(0, len(traj) - 1, num=8, dtype=int)
        decoded = decode_active_latents(vae, traj[frame_indices], active_dims, device)
        for col_idx, t_step in enumerate(frame_indices):
            ax = axes[row_idx, col_idx]
            ax.imshow(decoded[col_idx])
            ax.set_title(f"Dream {row_idx + 1} t={t_step}", fontsize=8)
            ax.axis("off")

    fig.suptitle(f"DreamEnv Rollout Filmstrip (tau={tau:.1f}, up to 200 steps)", fontsize=12)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_sanity_check(
    dynamics_ckpt: Path,
    vae_ckpt: Path,
    latents_dir: Path,
    splits_path: Path,
    active_dims_path: Path,
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
) -> None:
    """Roll out 20x200 dreams at tau=0.5/1.0/1.2 and save filmstrips for tau=0.5 and 1.0."""
    logger = setup_logger("dream_env")
    set_seed(seed)

    active_dims = load_active_dims(active_dims_path)
    with open(splits_path, "r", encoding="utf-8") as f:
        train_ids = [int(x) for x in json.load(f)["train"]]
    train_episodes = load_split_episodes(latents_dir, train_ids, active_dims)

    dyn_ckpt = torch.load(dynamics_ckpt, map_location=device)
    model = MDNRNN(
        z_dim=int(dyn_ckpt["z_dim"]),
        action_dim=int(dyn_ckpt.get("action_dim", 3)),
        hidden_size=int(dyn_ckpt.get("hidden_size", 256)),
        num_gaussians=int(dyn_ckpt.get("num_gaussians", 5)),
    ).to(device)
    model.load_state_dict(dyn_ckpt["model_state_dict"])
    model.eval()

    v_ckpt = torch.load(vae_ckpt, map_location=device)
    vae = ConvVAE(z_dim=int(v_ckpt.get("z_dim", 32))).to(device)
    vae.load_state_dict(v_ckpt["model_state_dict"])
    vae.eval()

    taus = (0.5, 1.0, 1.2)
    num_dreams = 20
    dream_steps = 200

    for tau in taus:
        env = DreamEnv(
            model=model,
            train_episodes=train_episodes,
            tau=tau,
            max_steps=dream_steps,
            seed=seed,
            device=device,
        )
        abs_z_curves = np.zeros((num_dreams, dream_steps + 1), dtype=np.float64)
        cum_rewards: list[float] = []
        done_fired_count = 0
        saved_trajs: list[np.ndarray] = []

        for d_idx in range(num_dreams):
            z, _ = env.reset(seed=seed + d_idx)
            policy = SmoothedRandomPolicy(np.random.default_rng(seed + 1000 + d_idx))
            traj = [z]
            abs_z_curves[d_idx, 0] = float(np.mean(np.abs(z)))
            ep_reward = 0.0
            done_fired = False

            for t in range(1, dream_steps + 1):
                action = policy.sample_action()
                z, rew, terminated, truncated, _ = env.step(action)
                traj.append(z)
                ep_reward += rew
                abs_z_curves[d_idx, t] = float(np.mean(np.abs(z)))
                if terminated:
                    done_fired = True
                if terminated or truncated:
                    if t < dream_steps:
                        abs_z_curves[d_idx, t + 1 :] = abs_z_curves[d_idx, t]
                    break

            cum_rewards.append(ep_reward)
            if done_fired:
                done_fired_count += 1
            if len(saved_trajs) < 3:
                saved_trajs.append(np.stack(traj, axis=0))

        mean_curve = abs_z_curves.mean(axis=0)
        logger.info(
            "Dream sanity tau=%.1f (20x%d steps) | mean |z| at t=[0,50,100,150,200]: "
            "[%.3f, %.3f, %.3f, %.3f, %.3f] | max=%.3f | mean_cum_rew=%.2f±%.2f | done_fired=%.2f",
            tau,
            dream_steps,
            mean_curve[0],
            mean_curve[50],
            mean_curve[100],
            mean_curve[150],
            mean_curve[200],
            float(abs_z_curves.max()),
            float(np.mean(cum_rewards)),
            float(np.std(cum_rewards)),
            done_fired_count / num_dreams,
        )

        if abs(tau - 0.5) < 1e-6 or abs(tau - 1.0) < 1e-6:
            filmstrip_path = out_dir / f"dream_filmstrip_tau{tau:.1f}.png"
            save_filmstrip(vae, saved_trajs, active_dims, device, filmstrip_path, tau=tau)
            logger.info("Saved dream filmstrip -> %s", filmstrip_path)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for DreamEnv sanity checks."""
    parser = argparse.ArgumentParser(description="Run DreamEnv stability and filmstrip checks.")
    parser.add_argument("--dynamics-ckpt", type=str, default="checkpoints/mdn_rnn/seed42/mdn_rnn_best.pt")
    parser.add_argument("--vae-ckpt", type=str, default="checkpoints/vae/vae_best.pt")
    parser.add_argument("--latents-dir", type=str, default="data/latents")
    parser.add_argument("--splits-file", type=str, default="data/splits.json")
    parser.add_argument("--active-dims-file", type=str, default="data/active_dims.json")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_sanity_check(
        dynamics_ckpt=resolve_path(args.dynamics_ckpt),
        vae_ckpt=resolve_path(args.vae_ckpt),
        latents_dir=resolve_path(args.latents_dir),
        splits_path=resolve_path(args.splits_file),
        active_dims_path=resolve_path(args.active_dims_file),
        out_dir=resolve_path(args.out_dir),
        device=resolve_device(args.device),
        seed=args.seed,
    )
