"""Identify active VAE latent dimensions and inspect Stage 2 label statistics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import ensure_dir, resolve_path, setup_logger


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for active-dimension discovery and label stats."""
    parser = argparse.ArgumentParser(
        description="Compute per-dim val KL from latents, save active_dims.json, and check labels."
    )
    parser.add_argument(
        "--latents-dir",
        type=str,
        default="data/latents",
        help="Directory with encoded episode_*.npz files (default: data/latents).",
    )
    parser.add_argument(
        "--splits-file",
        type=str,
        default="data/splits.json",
        help="Path to data/splits.json (default: data/splits.json).",
    )
    parser.add_argument(
        "--kl-threshold",
        type=float,
        default=0.05,
        help="Minimum val mean KL (nats) to keep a latent dimension (default: 0.05).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1000,
        help="Time-limit truncation length; episodes with T < max_steps are real terminals.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/active_dims.json",
        help="Output JSON path for active dims (default: data/active_dims.json).",
    )
    return parser.parse_args()


def main() -> None:
    """Compute active latent dims on val split and report terminal/tile-event stats."""
    args = parse_args()
    logger = setup_logger("find_active_dims")

    latents_dir = resolve_path(args.latents_dir)
    splits_path = resolve_path(args.splits_file)
    out_path = resolve_path(args.out)

    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    train_ids = set(int(x) for x in splits["train"])
    val_ids = set(int(x) for x in splits["val"])

    val_frames = 0
    val_kl_sum: np.ndarray | None = None

    total_terminal_steps = 0
    train_terminal_steps = 0
    val_terminal_steps = 0
    post_skip_terminal_steps = 0

    tile_rewards_raw: list[np.ndarray] = []
    tile_rewards_plus_step_cost: list[np.ndarray] = []
    total_tile_events = 0

    latent_files = sorted(latents_dir.glob("episode_*.npz"))
    if not latent_files:
        raise FileNotFoundError(f"No episode_*.npz files found in {latents_dir}")

    for path in latent_files:
        ep_id = int(path.stem.split("_")[-1])
        with np.load(path) as data:
            mu = data["mu"]
            logvar = data["logvar"]
            rewards = data["rewards"]
            tile_event = data["tile_event"]
            skip_frames = int(data["skip_frames"])

        ep_len = len(rewards)
        is_terminal_ep = ep_len < args.max_steps
        if is_terminal_ep:
            total_terminal_steps += 1
            if ep_id in train_ids:
                train_terminal_steps += 1
            elif ep_id in val_ids:
                val_terminal_steps += 1
            if ep_len - 1 >= skip_frames:
                post_skip_terminal_steps += 1

        # Post-skip tile events and reward bonus (CarRacing base step cost is -0.1)
        if ep_len > skip_frames:
            te_mask = tile_event[skip_frames:]
            r_post = rewards[skip_frames:]
            if np.any(te_mask):
                r_te = r_post[te_mask]
                tile_rewards_raw.append(r_te)
                tile_rewards_plus_step_cost.append(r_te + 0.1)
                total_tile_events += int(np.sum(te_mask))

        if ep_id in val_ids and ep_len > skip_frames:
            m = mu[skip_frames:].astype(np.float64)
            lv = logvar[skip_frames:].astype(np.float64)
            kl = -0.5 * (1.0 + lv - np.square(m) - np.exp(lv))
            if val_kl_sum is None:
                val_kl_sum = np.zeros(m.shape[1], dtype=np.float64)
            val_kl_sum += kl.sum(axis=0)
            val_frames += len(m)

    if val_kl_sum is None or val_frames == 0:
        raise RuntimeError("No validation frames found to compute per-dim KL.")

    val_kl_mean = val_kl_sum / val_frames
    active_dims = [int(i) for i, kl_val in enumerate(val_kl_mean) if kl_val > args.kl_threshold]

    payload = {
        "kl_threshold": float(args.kl_threshold),
        "num_total_dims": int(len(val_kl_mean)),
        "num_active_dims": len(active_dims),
        "active_dims": active_dims,
        "per_dim_mean_kl": [round(float(x), 6) for x in val_kl_mean],
        "source_checkpoint": "checkpoints/vae/vae_best.pt",
    }
    ensure_dir(out_path.parent)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    all_raw = np.concatenate(tile_rewards_raw) if tile_rewards_raw else np.array([], dtype=np.float32)
    all_bonus = (
        np.concatenate(tile_rewards_plus_step_cost)
        if tile_rewards_plus_step_cost
        else np.array([], dtype=np.float32)
    )

    logger.info("Saved %d active dims to %s: %s", len(active_dims), out_path, active_dims)
    logger.info(
        "Real done_terminated steps (T < %d): total=%d (train=%d, val=%d, post_skip=%d)",
        args.max_steps,
        total_terminal_steps,
        train_terminal_steps,
        val_terminal_steps,
        post_skip_terminal_steps,
    )
    if len(all_bonus) > 0:
        logger.info(
            "Tile-event steps (post-skip): count=%d | raw reward mean=%.4f (min=%.4f, max=%.4f) | "
            "tile pickup reward (reward+0.1): mean=%.4f, median=%.4f, min=%.4f, max=%.4f",
            total_tile_events,
            float(all_raw.mean()),
            float(all_raw.min()),
            float(all_raw.max()),
            float(all_bonus.mean()),
            float(np.median(all_bonus)),
            float(all_bonus.min()),
            float(all_bonus.max()),
        )


if __name__ == "__main__":
    main()
