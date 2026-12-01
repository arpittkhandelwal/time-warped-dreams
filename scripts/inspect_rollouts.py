"""Inspect a saved rollout .npz file by rendering a 4x4 grid of 16 frames."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import ensure_dir, resolve_path, setup_logger


def find_default_rollout(rollouts_dir: Path) -> Optional[Path]:
    """Return the first sorted .npz rollout file in ``rollouts_dir``, if any."""
    if not rollouts_dir.exists():
        return None
    files = sorted(rollouts_dir.glob("*.npz"))
    return files[0] if files else None


def save_rollout_grid(rollout_path: Path, out_path: Path, num_frames: int = 16) -> None:
    """Load a rollout .npz and save a 4x4 grid of evenly spaced frames."""
    with np.load(rollout_path) as data:
        obs = data["obs"]
        rewards = data["rewards"]

    total_steps = len(obs)
    if total_steps == 0:
        raise ValueError(f"Rollout {rollout_path} contains 0 frames.")

    indices = np.linspace(0, total_steps - 1, num=num_frames, dtype=int)

    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for ax, idx in zip(axes.flat, indices):
        ax.imshow(obs[idx])
        ax.set_title(f"t={idx} | r={rewards[idx]:+.2f}", fontsize=9)
        ax.axis("off")

    fig.suptitle(
        f"{rollout_path.name} (T={total_steps}, total_reward={rewards.sum():.2f})",
        fontsize=12,
    )
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for rollout inspection."""
    parser = argparse.ArgumentParser(
        description="Save a 4x4 grid of 16 evenly spaced frames from a rollout .npz."
    )
    parser.add_argument(
        "rollout",
        nargs="?",
        default=None,
        help="Path to a rollout .npz file (defaults to first file in data/rollouts).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/rollout_grid.png",
        help="Output PNG path (default: data/rollout_grid.png).",
    )
    return parser.parse_args()


def main() -> None:
    """Load a rollout and write a 16-frame PNG grid."""
    args = parse_args()
    logger = setup_logger("inspect_rollouts")

    if args.rollout is not None:
        rollout_path = resolve_path(args.rollout)
    else:
        rollout_path = find_default_rollout(resolve_path("data/rollouts"))
        if rollout_path is None:
            raise FileNotFoundError(
                "No .npz rollout files found in data/rollouts. Pass a path explicitly."
            )

    out_path = resolve_path(args.out)
    save_rollout_grid(rollout_path=rollout_path, out_path=out_path)
    logger.info("Saved 16-frame rollout grid from %s -> %s", rollout_path, out_path)


if __name__ == "__main__":
    main()
