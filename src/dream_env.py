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

from src.calibration import IsotonicCalibrator
from src.collect_data import SmoothedRandomPolicy
from src.data.latent_seq import (
    EpisodeLatents,
    load_active_dims,
    load_split_episodes,
    load_v1_v2_splits,
)
from src.models.base import DynamicsModel
from src.models.mdn_rnn import MDNRNN
from src.models.vae import ConvVAE, resolve_device
from src.road_utils import compute_on_road_mask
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
        reward_mode: str = "expected_tile",
        sample_tile_reward: bool = False,
        tile_calibrator: Optional[IsotonicCalibrator] = None,
        mean_tile_bonus: float = 3.5035,
    ) -> None:
        if reward_mode not in ("head", "expected_tile"):
            raise ValueError(f"Unsupported reward_mode: {reward_mode}")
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
        self.reward_mode = reward_mode
        self.sample_tile_reward = bool(sample_tile_reward)
        self.tile_calibrator = tile_calibrator
        self.mean_tile_bonus = float(mean_tile_bonus)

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
        self,
        seed: Optional[int] = None,
        episode: Optional[EpisodeLatents] = None,
        start_step: Optional[int] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Sample a real TRAIN start slice (or use provided one), warm up state, return z_0."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if episode is None:
            ep_idx = int(self.rng.integers(0, len(self.train_episodes)))
            ep = self.train_episodes[ep_idx]
        else:
            ep = episode
        start = start_step
        if start is None:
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

        head_reward = float(out.reward.item())
        done_prob = float(out.done_prob.item())
        tile_prob = float(out.tile_prob.item())
        tile_prob_cal = (
            self.tile_calibrator.predict_scalar(tile_prob)
            if self.tile_calibrator is not None
            else tile_prob
        )
        if self.reward_mode == "head":
            reward = head_reward
        else:
            if self.sample_tile_reward:
                hit = 1.0 if float(self.rng.random()) < tile_prob_cal else 0.0
                reward = hit * self.mean_tile_bonus - 0.1
            else:
                reward = tile_prob_cal * self.mean_tile_bonus - 0.1

        terminated = bool(done_prob >= self.done_threshold)
        truncated = bool(self.steps >= self.max_steps)

        z_np = self._z.squeeze(0).cpu().numpy()
        info = {
            "hidden_state": self.hidden_state.detach().cpu().numpy(),
            "tile_prob": tile_prob,
            "tile_prob_calibrated": tile_prob_cal,
            "head_reward": head_reward,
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


def pick_onroad_r2_starts(
    train_episodes: list[EpisodeLatents],
    rollouts_r2_dir: Path,
    context_steps: int = 10,
    num_starts: int = 3,
    seed: int = 42,
) -> list[tuple[EpisodeLatents, int]]:
    """Pick ``num_starts`` on-road follower start slices from ``train_r2``."""
    with open(rollouts_r2_dir / "manifest.json", "r", encoding="utf-8") as f:
        ep_modes = json.load(f)["episodes"]

    r2_followers = [
        ep
        for ep in train_episodes
        if ep.source == "r2"
        and ep_modes.get(f"episode_{ep.episode_id:05d}.npz") == "follower"
        and len(ep.mu) > context_steps + 50
    ]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(r2_followers))
    chosen: list[tuple[EpisodeLatents, int]] = []
    for idx in perm:
        ep = r2_followers[int(idx)]
        with np.load(rollouts_r2_dir / f"episode_{ep.episode_id:05d}.npz") as d:
            obs_post = d["obs"][ep.skip_frames :]
        on_road, _ = compute_on_road_mask(obs_post)
        # Look for t0 in [context_steps, 150] where car is solidly on-road
        valid_t0 = [
            t0
            for t0 in range(context_steps, min(150, len(on_road)))
            if bool(on_road[t0]) and bool(on_road[t0 - 1])
        ]
        if valid_t0:
            t0 = int(valid_t0[len(valid_t0) // 3])
            chosen.append((ep, t0 - context_steps))
            if len(chosen) == num_starts:
                break
    return chosen


def run_sanity_check(
    dynamics_ckpt: Path,
    vae_ckpt: Path,
    latents_dir: Path,
    latents_r2_dir: Path,
    rollouts_r2_dir: Path,
    splits_path: Path,
    active_dims_path: Path,
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
    reward_mode: str = "expected_tile",
    sample_tile_reward: bool = False,
    calibrator_path: Optional[Path] = None,
    on_road_r2_filmstrip: bool = False,
) -> None:
    """Roll out 20x200 dreams at tau=0.5/1.0/1.2 and save filmstrips."""
    logger = setup_logger("dream_env")
    set_seed(seed)

    active_dims = load_active_dims(active_dims_path)
    loaded = load_v1_v2_splits(
        splits_path=splits_path,
        latents_v1_dir=latents_dir,
        latents_r2_dir=latents_r2_dir,
        active_dims=active_dims,
    )
    train_episodes = loaded["train"]

    tile_calibrator: Optional[IsotonicCalibrator] = None
    mean_tile_bonus = 3.5053
    if calibrator_path is not None and calibrator_path.exists():
        with open(calibrator_path, "r", encoding="utf-8") as f:
            cal_data = json.load(f)
        tile_calibrator = IsotonicCalibrator.from_dict(cal_data)
        mean_tile_bonus = float(cal_data.get("mean_tile_bonus", mean_tile_bonus))
        logger.info("Loaded tile calibrator from %s (mean_tile_bonus=%.4f)", calibrator_path, mean_tile_bonus)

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
            reward_mode=reward_mode,
            sample_tile_reward=sample_tile_reward,
            tile_calibrator=tile_calibrator,
            mean_tile_bonus=mean_tile_bonus,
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

    if on_road_r2_filmstrip:
        onroad_starts = pick_onroad_r2_starts(
            train_episodes=train_episodes,
            rollouts_r2_dir=rollouts_r2_dir,
            context_steps=10,
            num_starts=3,
            seed=seed,
        )
        env = DreamEnv(
            model=model,
            train_episodes=train_episodes,
            tau=0.5,
            max_steps=200,
            seed=seed,
            device=device,
            reward_mode=reward_mode,
            sample_tile_reward=sample_tile_reward,
            tile_calibrator=tile_calibrator,
            mean_tile_bonus=mean_tile_bonus,
        )
        onroad_trajs: list[np.ndarray] = []
        for idx, (ep, start_step) in enumerate(onroad_starts):
            z, _ = env.reset(seed=seed + 500 + idx, episode=ep, start_step=start_step)
            policy = SmoothedRandomPolicy(np.random.default_rng(seed + 2000 + idx))
            traj = [z]
            for _ in range(200):
                z, _, terminated, truncated, _ = env.step(policy.sample_action())
                traj.append(z)
                if terminated or truncated:
                    break
            onroad_trajs.append(np.stack(traj, axis=0))
        onroad_path = out_dir / "dream_v2_onroad_filmstrip_tau0.5.png"
        save_filmstrip(vae, onroad_trajs, active_dims, device, onroad_path, tau=0.5)
        logger.info("Saved on-road follower dream filmstrip -> %s", onroad_path)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for DreamEnv sanity checks."""
    parser = argparse.ArgumentParser(description="Run DreamEnv stability and filmstrip checks.")
    parser.add_argument("--dynamics-ckpt", type=str, default="checkpoints/mdn_rnn/seed42/mdn_rnn_best.pt")
    parser.add_argument("--vae-ckpt", type=str, default="checkpoints/vae/vae_best.pt")
    parser.add_argument("--latents-dir", type=str, default="data/latents")
    parser.add_argument("--latents-r2-dir", type=str, default="data/latents_r2")
    parser.add_argument("--rollouts-r2-dir", type=str, default="data/rollouts_r2")
    parser.add_argument("--splits-file", type=str, default="data/splits.json")
    parser.add_argument("--active-dims-file", type=str, default="data/active_dims.json")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--calibrator", type=str, default="checkpoints/mdn_rnn/seed42/tile_calibrator.json")
    parser.add_argument("--reward-mode", type=str, default="expected_tile", choices=("head", "expected_tile"))
    parser.add_argument("--sample-tile-reward", action="store_true")
    parser.add_argument("--on-road-r2", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cal_path = resolve_path(args.calibrator) if args.calibrator else None
    run_sanity_check(
        dynamics_ckpt=resolve_path(args.dynamics_ckpt),
        vae_ckpt=resolve_path(args.vae_ckpt),
        latents_dir=resolve_path(args.latents_dir),
        latents_r2_dir=resolve_path(args.latents_r2_dir),
        rollouts_r2_dir=resolve_path(args.rollouts_r2_dir),
        splits_path=resolve_path(args.splits_file),
        active_dims_path=resolve_path(args.active_dims_file),
        out_dir=resolve_path(args.out_dir),
        device=resolve_device(args.device),
        seed=args.seed,
        reward_mode=args.reward_mode,
        sample_tile_reward=args.sample_tile_reward,
        calibrator_path=cal_path,
        on_road_r2_filmstrip=args.on_road_r2,
    )
