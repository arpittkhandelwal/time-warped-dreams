"""Sanity-check script for the Gymnasium CarRacing environment."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Allow running directly as `python scripts/check_env.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import ensure_dir, make_car_racing_env, resolve_path, setup_logger


def main() -> None:
    """Create CarRacing, run a few random steps, log specs, and save one frame."""
    logger = setup_logger("check_env")
    env, env_id = make_car_racing_env(render_mode="rgb_array")
    logger.info("Created environment: %s", env_id)
    logger.info("Action space: %s", env.action_space)
    logger.info("Observation space: %s", env.observation_space)

    obs, _ = env.reset(seed=0)
    env.action_space.seed(0)
    logger.info("Initial observation shape=%s, dtype=%s", obs.shape, obs.dtype)

    num_steps = 15
    last_reward = 0.0
    sample_frame = obs
    for step in range(num_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        last_reward = float(reward)
        sample_frame = obs
        if terminated or truncated:
            logger.info("Episode ended early at step %d", step + 1)
            break

    logger.info(
        "After %d steps: obs shape=%s, dtype=%s, last_reward=%.4f",
        num_steps,
        obs.shape,
        obs.dtype,
        last_reward,
    )

    out_dir = ensure_dir(resolve_path("data"))
    out_path = out_dir / "sample_frame.png"
    plt.imsave(out_path, sample_frame)
    logger.info("Saved sample frame to %s", out_path)

    env.close()


if __name__ == "__main__":
    main()
