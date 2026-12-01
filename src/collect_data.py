"""Collect baseline CarRacing rollouts using a smoothed random policy."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm

# Allow running directly as `python src/collect_data.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import ensure_dir, make_car_racing_env, resolve_path, setup_logger


@dataclass(frozen=True)
class SmoothedPolicyConfig:
    """Parameters controlling the temporally smoothed random CarRacing policy."""

    # AR(1) smoothing coefficients in [0, 1): higher = smoother trajectories
    steer_smoothing: float = 0.8
    gas_smoothing: float = 0.7
    # Steering: zero-mean normal innovation
    steer_std: float = 0.5
    # Gas: biased toward positive acceleration
    gas_mean: float = 0.65
    gas_std: float = 0.25
    # Brake: applied infrequently with small magnitude
    brake_prob: float = 0.05
    brake_max: float = 0.4


class SmoothedRandomPolicy:
    """Mildly smoothed random policy so the car drives forward instead of spinning."""

    def __init__(
        self,
        rng: np.random.Generator,
        config: Optional[SmoothedPolicyConfig] = None,
    ) -> None:
        self.rng = rng
        self.config = config or SmoothedPolicyConfig()
        self.steer = 0.0
        self.gas = self.config.gas_mean

    def sample_action(self) -> np.ndarray:
        """Sample a single ``[steer, gas, brake]`` action as ``float32``."""
        cfg = self.config

        steer_target = float(self.rng.normal(0.0, cfg.steer_std))
        self.steer = (
            cfg.steer_smoothing * self.steer
            + (1.0 - cfg.steer_smoothing) * steer_target
        )
        steer = float(np.clip(self.steer, -1.0, 1.0))

        gas_target = float(self.rng.normal(cfg.gas_mean, cfg.gas_std))
        self.gas = (
            cfg.gas_smoothing * self.gas
            + (1.0 - cfg.gas_smoothing) * gas_target
        )
        gas = float(np.clip(self.gas, 0.0, 1.0))

        if float(self.rng.random()) < cfg.brake_prob:
            brake = float(self.rng.uniform(0.0, cfg.brake_max))
        else:
            brake = 0.0

        return np.array([steer, gas, brake], dtype=np.float32)


def episode_file_path(out_dir: Path, episode_idx: int) -> Path:
    """Return the standardized output path for an episode index."""
    return out_dir / f"episode_{episode_idx:05d}.npz"


def collect_single_episode(args: tuple[int, int, int, str]) -> tuple[int, int, str]:
    """Collect and save one episode to a compressed .npz file.

    Returns ``(episode_idx, num_steps, status)`` where status is ``'saved'`` or
    ``'skipped'``.
    """
    episode_idx, max_steps, base_seed, out_dir_str = args
    out_dir = Path(out_dir_str)
    out_path = episode_file_path(out_dir, episode_idx)

    if out_path.exists():
        return episode_idx, 0, "skipped"

    episode_seed = base_seed + episode_idx
    rng = np.random.default_rng(episode_seed)
    policy = SmoothedRandomPolicy(rng=rng)

    env, _ = make_car_racing_env(render_mode=None)
    obs_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []
    reward_list: list[float] = []
    done_list: list[bool] = []

    try:
        obs, _ = env.reset(seed=episode_seed)
        env.action_space.seed(episode_seed)

        for _ in range(max_steps):
            action = policy.sample_action()
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)

            obs_list.append(np.asarray(obs, dtype=np.uint8))
            action_list.append(action)
            reward_list.append(float(reward))
            done_list.append(done)

            obs = next_obs
            if done:
                break
    finally:
        env.close()

    obs_arr = np.stack(obs_list, axis=0).astype(np.uint8, copy=False)
    actions_arr = np.stack(action_list, axis=0).astype(np.float32, copy=False)
    rewards_arr = np.asarray(reward_list, dtype=np.float32)
    dones_arr = np.asarray(done_list, dtype=bool)

    # Write atomically via a temporary file so interrupted runs leave no partial .npz
    tmp_path = out_dir / f".tmp_episode_{episode_idx:05d}_{os.getpid()}.npz"
    with open(tmp_path, "wb") as f:
        np.savez_compressed(
            f,
            obs=obs_arr,
            actions=actions_arr,
            rewards=rewards_arr,
            dones=dones_arr,
        )
    os.replace(tmp_path, out_path)

    return episode_idx, len(obs_list), "saved"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for rollout collection."""
    parser = argparse.ArgumentParser(
        description="Collect CarRacing rollouts with a smoothed random policy."
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1000,
        help="Total number of episodes to collect (default: 1000).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1000,
        help="Maximum steps per episode (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed; episode i uses seed + i (default: 0).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/rollouts",
        help="Output directory for compressed .npz rollouts (default: data/rollouts).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of multiprocessing worker processes (default: 4).",
    )
    return parser.parse_args()


def main() -> None:
    """Run parallel rollout collection with resume support."""
    args = parse_args()
    logger = setup_logger("collect_data")

    out_dir = ensure_dir(resolve_path(args.out))
    logger.info(
        "Collecting %d episodes (max_steps=%d, base_seed=%d, workers=%d) -> %s",
        args.episodes,
        args.max_steps,
        args.seed,
        args.num_workers,
        out_dir,
    )

    pending_tasks: list[tuple[int, int, int, str]] = []
    skipped_count = 0
    for ep_idx in range(args.episodes):
        if episode_file_path(out_dir, ep_idx).exists():
            skipped_count += 1
        else:
            pending_tasks.append((ep_idx, args.max_steps, args.seed, str(out_dir)))

    if skipped_count > 0:
        logger.info("Skipping %d existing episode file(s).", skipped_count)

    saved_count = 0
    total_steps = 0

    with tqdm(
        total=args.episodes,
        initial=skipped_count,
        desc="Collecting rollouts",
        unit="ep",
    ) as pbar:
        if pending_tasks:
            if args.num_workers <= 1:
                for task in pending_tasks:
                    _, steps, status = collect_single_episode(task)
                    if status == "saved":
                        saved_count += 1
                        total_steps += steps
                    pbar.update(1)
            else:
                with mp.Pool(processes=args.num_workers) as pool:
                    for _, steps, status in pool.imap_unordered(
                        collect_single_episode, pending_tasks
                    ):
                        if status == "saved":
                            saved_count += 1
                            total_steps += steps
                        pbar.update(1)

    logger.info(
        "Done. Saved=%d, Skipped=%d, Total new steps=%d",
        saved_count,
        skipped_count,
        total_steps,
    )


if __name__ == "__main__":
    main()
