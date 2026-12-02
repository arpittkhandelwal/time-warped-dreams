"""Collect CarRacing rollouts with smoothed-random or pixel-based road-follower policies."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from tqdm import tqdm

# Allow running directly as `python src/collect_data.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_utils import compute_on_road_mask, road_gray_mask
from src.utils import ensure_dir, make_car_racing_env, resolve_path, setup_logger


@dataclass(frozen=True)
class SmoothedPolicyConfig:
    """Parameters controlling the temporally smoothed random CarRacing policy."""

    steer_smoothing: float = 0.8
    gas_smoothing: float = 0.7
    steer_std: float = 0.5
    gas_mean: float = 0.65
    gas_std: float = 0.25
    brake_prob: float = 0.05
    brake_max: float = 0.4


@dataclass(frozen=True)
class RoadFollowerConfig:
    """Parameters controlling the pixel-based CarRacing road follower."""

    lookahead_rows: slice = slice(40, 64)
    lookahead_cols: slice = slice(8, 88)
    car_center_x: float = 47.5
    kp_steer: float = 2.0
    steer_noise_std: float = 0.06
    gas_cruise: float = 0.35
    gas_sharp_turn: float = 0.10
    far_offset_threshold: float = 0.30
    brake_amount: float = 0.30
    # Kick parameters for the follower_kick recovery mode
    kick_prob: float = 0.015
    kick_min_len: int = 5
    kick_max_len: int = 20
    kick_warmup_steps: int = 55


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

    def sample_action(self, obs: Optional[np.ndarray] = None) -> np.ndarray:
        """Sample a single ``[steer, gas, brake]`` action as ``float32``."""
        del obs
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


class RoadFollowerPolicy:
    """Pixel-based road centroid follower with optional random kick recovery segments."""

    def __init__(
        self,
        rng: np.random.Generator,
        with_kicks: bool = False,
        config: Optional[RoadFollowerConfig] = None,
    ) -> None:
        self.rng = rng
        self.with_kicks = with_kicks
        self.config = config or RoadFollowerConfig()
        self.kick_policy = SmoothedRandomPolicy(rng=rng)
        self.kick_remaining = 0
        self.step_count = 0
        self.last_steer = 0.0

    def _follow_step(self, obs: np.ndarray) -> np.ndarray:
        cfg = self.config
        patch = obs[cfg.lookahead_rows, cfg.lookahead_cols]
        mask = road_gray_mask(patch)
        col_offset = cfg.lookahead_cols.start or 0

        if not np.any(mask):
            # Fallback to wider field-of-view if tight lookahead misses a sharp curve
            wide_patch = obs[20:76, :]
            mask = road_gray_mask(wide_patch)
            col_offset = 0

        if np.any(mask):
            _, cols = np.nonzero(mask)
            cx = float(cols.mean()) + col_offset
            err = (cx - cfg.car_center_x) / cfg.car_center_x
            noise = float(self.rng.normal(0.0, cfg.steer_noise_std))
            steer = float(np.clip(cfg.kp_steer * err + noise, -1.0, 1.0))
            self.last_steer = steer

            if abs(err) > cfg.far_offset_threshold:
                gas = cfg.gas_sharp_turn
                brake = cfg.brake_amount
            else:
                gas = cfg.gas_cruise
                brake = 0.0
        else:
            # Gentle turn toward last seen road direction while searching
            steer = float(np.clip(self.last_steer, -1.0, 1.0))
            gas = cfg.gas_sharp_turn
            brake = 0.15

        return np.array([steer, gas, brake], dtype=np.float32)

    def sample_action(self, obs: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute follower action or random kick segment action."""
        self.step_count += 1
        cfg = self.config

        if self.with_kicks:
            if self.kick_remaining > 0:
                self.kick_remaining -= 1
                return self.kick_policy.sample_action()
            if (
                self.step_count > cfg.kick_warmup_steps
                and float(self.rng.random()) < cfg.kick_prob
            ):
                self.kick_remaining = int(
                    self.rng.integers(cfg.kick_min_len, cfg.kick_max_len + 1)
                )
                return self.kick_policy.sample_action()

        assert obs is not None, "RoadFollowerPolicy requires observation frame."
        return self._follow_step(obs)


def choose_episode_mode(policy_arg: str, episode_seed: int) -> str:
    """Deterministically assign policy mode for an episode."""
    if policy_arg != "mix":
        return policy_arg
    rng = np.random.default_rng(episode_seed + 999999)
    u = float(rng.random())
    if u < 0.50:
        return "follower"
    if u < 0.80:
        return "follower_kick"
    return "smoothed_random"


def build_policy(mode: str, rng: np.random.Generator) -> Any:
    """Instantiate policy object for the given mode."""
    if mode == "smoothed_random":
        return SmoothedRandomPolicy(rng=rng)
    if mode == "follower":
        return RoadFollowerPolicy(rng=rng, with_kicks=False)
    if mode == "follower_kick":
        return RoadFollowerPolicy(rng=rng, with_kicks=True)
    raise ValueError(f"Unknown policy mode: {mode}")


def episode_file_path(out_dir: Path, episode_idx: int) -> Path:
    """Return the standardized output path for an episode index."""
    return out_dir / f"episode_{episode_idx:05d}.npz"


def collect_single_episode(
    args: tuple[int, int, int, str, str],
) -> tuple[int, int, str, str]:
    """Collect and save one episode to a compressed .npz file."""
    episode_idx, max_steps, base_seed, out_dir_str, policy_arg = args
    out_dir = Path(out_dir_str)
    out_path = episode_file_path(out_dir, episode_idx)
    episode_seed = base_seed + episode_idx
    mode = choose_episode_mode(policy_arg, episode_seed)

    if out_path.exists():
        return episode_idx, 0, "skipped", mode

    rng = np.random.default_rng(episode_seed)
    policy = build_policy(mode, rng=rng)

    env, _ = make_car_racing_env(render_mode=None)
    obs_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []
    reward_list: list[float] = []
    done_list: list[bool] = []

    try:
        obs, _ = env.reset(seed=episode_seed)
        env.action_space.seed(episode_seed)

        for _ in range(max_steps):
            action = policy.sample_action(obs)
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

    return episode_idx, len(obs_list), "saved", mode


def summarize_collection(
    out_dir: Path,
    episodes: int,
    base_seed: int,
    policy_arg: str,
    logger: Any,
) -> dict[str, Any]:
    """Compute per-mode episode length, tiles, reward, and on-road fraction."""
    by_mode: dict[str, dict[str, list[float]]] = {}
    manifest_modes: dict[str, str] = {}

    for ep_idx in range(episodes):
        path = episode_file_path(out_dir, ep_idx)
        if not path.exists():
            continue
        mode = choose_episode_mode(policy_arg, base_seed + ep_idx)
        manifest_modes[path.name] = mode

        with np.load(path) as d:
            obs = d["obs"]
            rewards = d["rewards"]

        on_road, _ = compute_on_road_mask(obs)
        tiles = int(np.sum(rewards > 0.0))
        tot_rew = float(np.sum(rewards))
        road_frac = float(np.mean(on_road))

        bucket = by_mode.setdefault(
            mode, {"lengths": [], "tiles": [], "rewards": [], "on_road": []}
        )
        bucket["lengths"].append(float(len(rewards)))
        bucket["tiles"].append(float(tiles))
        bucket["rewards"].append(tot_rew)
        bucket["on_road"].append(road_frac)

    summary: dict[str, Any] = {"policy": policy_arg, "base_seed": base_seed, "modes": {}, "episodes": manifest_modes}
    for mode, stats in sorted(by_mode.items()):
        summary["modes"][mode] = {
            "count": len(stats["lengths"]),
            "mean_length": float(np.mean(stats["lengths"])),
            "mean_tiles": float(np.mean(stats["tiles"])),
            "mean_total_reward": float(np.mean(stats["rewards"])),
            "mean_on_road_frac": float(np.mean(stats["on_road"])),
        }
        m_s = summary["modes"][mode]
        logger.info(
            "Mode %-15s (n=%3d): mean_len=%.1f | mean_tiles=%.2f | mean_rew=%.2f | on_road=%.2f%%",
            mode,
            m_s["count"],
            m_s["mean_length"],
            m_s["mean_tiles"],
            m_s["mean_total_reward"],
            100.0 * m_s["mean_on_road_frac"],
        )

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for rollout collection."""
    parser = argparse.ArgumentParser(
        description="Collect CarRacing rollouts with smoothed-random or road-follower policies."
    )
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="data/rollouts")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--policy",
        type=str,
        default="smoothed_random",
        choices=("smoothed_random", "follower", "follower_kick", "mix"),
        help="Policy mode ('mix' = 50%% follower, 30%% follower_kick, 20%% smoothed_random).",
    )
    return parser.parse_args()


def main() -> None:
    """Run parallel rollout collection with resume support and mode summary."""
    args = parse_args()
    logger = setup_logger("collect_data")

    out_dir = ensure_dir(resolve_path(args.out))
    logger.info(
        "Collecting %d episodes (policy=%s, max_steps=%d, base_seed=%d, workers=%d) -> %s",
        args.episodes,
        args.policy,
        args.max_steps,
        args.seed,
        args.num_workers,
        out_dir,
    )

    pending_tasks: list[tuple[int, int, int, str, str]] = []
    skipped_count = 0
    for ep_idx in range(args.episodes):
        if episode_file_path(out_dir, ep_idx).exists():
            skipped_count += 1
        else:
            pending_tasks.append(
                (ep_idx, args.max_steps, args.seed, str(out_dir), args.policy)
            )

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
                    _, steps, status, _ = collect_single_episode(task)
                    if status == "saved":
                        saved_count += 1
                        total_steps += steps
                    pbar.update(1)
            else:
                with mp.Pool(processes=args.num_workers) as pool:
                    for _, steps, status, _ in pool.imap_unordered(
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
    summarize_collection(out_dir, args.episodes, args.seed, args.policy, logger)


if __name__ == "__main__":
    main()
