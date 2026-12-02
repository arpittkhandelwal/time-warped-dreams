"""Dataset sanity checks and frame inspection for CarRacing rollouts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import ensure_dir, resolve_path, setup_logger


def analyze_hud_and_zoom(
    rollout_files: list[Path],
    num_episodes_for_pixel_check: int = 10,
    max_initial_frames: int = 80,
) -> tuple[int, int]:
    """Estimate bottom black HUD row count and initial zoom-in frame count.

    Uses pixel statistics across a sample of episodes:
    - HUD rows are detected as contiguous bottom rows whose median pixel
      intensity across frames is near zero (black bar background).
    - Zoom-in frames are detected by tracking the black border fraction on the
      top rows (which disappears once the camera finishes zooming in).
    """
    sample_files = rollout_files[:num_episodes_for_pixel_check]
    row_means: list[np.ndarray] = []
    car_areas: list[np.ndarray] = []

    for path in sample_files:
        with np.load(path) as data:
            obs = data["obs"]
        # Steady-state frames after zoom-in (t >= 60) for clean HUD row profile
        steady = obs[min(60, len(obs) - 1) :]
        row_means.append(steady.mean(axis=(0, 2, 3)))

        # Red car sits near lower-center (rows 60..84, cols 35..55); area grows until full zoom
        head = obs[: min(max_initial_frames, len(obs))]
        car_mask = (
            (head[:, 60:84, 35:55, 0] > 150)
            & (head[:, 60:84, 35:55, 1] < 80)
            & (head[:, 60:84, 35:55, 2] < 80)
        )
        car_areas.append(car_mask.sum(axis=(1, 2)))

    avg_row_intensity = np.mean(row_means, axis=0)
    hud_rows = 0
    for r in range(len(avg_row_intensity) - 1, -1, -1):
        if avg_row_intensity[r] < 35.0:
            hud_rows += 1
        else:
            break

    median_car_area = np.median(car_areas, axis=0)
    steady_area = float(np.median(median_car_area[-10:]))
    zoom_indices = np.where(median_car_area >= 0.95 * steady_area)[0]
    zoom_frames = int(zoom_indices[0]) if len(zoom_indices) > 0 else 0

    return hud_rows, zoom_frames


def save_sample_frames(rollout_path: Path, out_path: Path) -> None:
    """Save 4 representative frames from one rollout to inspect HUD & zoom-in."""
    with np.load(rollout_path) as data:
        obs = data["obs"]

    frame_indices = [0, min(25, len(obs) - 1), min(50, len(obs) - 1), min(100, len(obs) - 1)]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, idx in zip(axes, frame_indices):
        ax.imshow(obs[idx])
        ax.set_title(f"{rollout_path.stem} | t={idx}", fontsize=10)
        # Draw horizontal tick grid every 12 rows to make HUD height easy to verify
        ax.set_yticks(np.arange(0, obs.shape[1], 12))
        ax.set_xticks([0, 32, 64, 95])
        ax.tick_params(labelsize=7)

    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset sanity checks."""
    parser = argparse.ArgumentParser(
        description="Compute sanity statistics over CarRacing .npz rollouts."
    )
    parser.add_argument(
        "--rollouts-dir",
        type=str,
        default="data/rollouts",
        help="Directory containing rollout .npz files (default: data/rollouts).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1000,
        help="Expected maximum episode length for early-termination count (default: 1000).",
    )
    parser.add_argument(
        "--sample-out",
        type=str,
        default="data/sample_frames_4.png",
        help="Output PNG path for 4 sample frames (default: data/sample_frames_4.png).",
    )
    return parser.parse_args()


def main() -> None:
    """Load all rollouts, compute sanity metrics, and save 4 sample frames."""
    args = parse_args()
    logger = setup_logger("dataset_stats")
    rollouts_dir = resolve_path(args.rollouts_dir)

    rollout_files = sorted(rollouts_dir.glob("*.npz"))
    if not rollout_files:
        raise FileNotFoundError(f"No .npz files found in {rollouts_dir}")

    lengths: list[int] = []
    ended_early = 0
    nan_inf_actions = 0
    nan_inf_rewards = 0
    total_steps = 0
    reward_sum = 0.0
    positive_reward_steps = 0
    early_done_episodes = 0

    for path in tqdm(rollout_files, desc="Scanning rollouts", unit="ep"):
        with np.load(path) as data:
            actions = data["actions"]
            rewards = data["rewards"]
            dones = data["dones"]

        ep_len = int(len(rewards))
        lengths.append(ep_len)
        if ep_len < args.max_steps:
            ended_early += 1

        if not np.all(np.isfinite(actions)):
            nan_inf_actions += 1
        if not np.all(np.isfinite(rewards)):
            nan_inf_rewards += 1

        total_steps += ep_len
        reward_sum += float(np.sum(rewards, dtype=np.float64))
        positive_reward_steps += int(np.sum(rewards > 0))

        # Check if done=True occurs strictly before the final recorded step
        if ep_len > 1 and bool(np.any(dones[:-1])):
            early_done_episodes += 1

    lengths_arr = np.asarray(lengths, dtype=np.int64)
    num_episodes = len(rollout_files)
    mean_reward = reward_sum / total_steps if total_steps > 0 else 0.0
    pct_positive_reward = (
        100.0 * positive_reward_steps / total_steps if total_steps > 0 else 0.0
    )
    frac_early_done = early_done_episodes / num_episodes

    hud_rows, zoom_frames = analyze_hud_and_zoom(rollout_files)
    sample_out = resolve_path(args.sample_out)
    save_sample_frames(rollout_files[0], sample_out)

    logger.info("=== Dataset Sanity Summary (%d episodes) ===", num_episodes)
    logger.info(
        "Episode lengths: min=%d, mean=%.2f, max=%d",
        int(lengths_arr.min()),
        float(lengths_arr.mean()),
        int(lengths_arr.max()),
    )
    logger.info(
        "Episodes shorter than max_steps (%d): %d / %d (%.2f%%)",
        args.max_steps,
        ended_early,
        num_episodes,
        100.0 * ended_early / num_episodes,
    )
    logger.info(
        "Episodes with NaN/Inf: actions=%d, rewards=%d",
        nan_inf_actions,
        nan_inf_rewards,
    )
    logger.info(
        "Total steps=%d | Mean step reward=%.6f | Steps with reward > 0: %d (%.2f%%)",
        total_steps,
        mean_reward,
        positive_reward_steps,
        pct_positive_reward,
    )
    logger.info(
        "Episodes with dones=True before last step: %d / %d (%.4f)",
        early_done_episodes,
        num_episodes,
        frac_early_done,
    )
    logger.info(
        "Heuristic frame analysis: black HUD bottom rows=%d, initial zoom-in frames=%d",
        hud_rows,
        zoom_frames,
    )
    logger.info("Saved 4 sample frames to %s", sample_out)


if __name__ == "__main__":
    main()
