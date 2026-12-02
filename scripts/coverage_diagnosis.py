"""Diagnose tile-event timing and on-road coverage across the 1,000 baseline episodes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.latent_seq import load_active_dims, load_split_episodes
from src.road_utils import (
    CAR_PATCH_COLS,
    CAR_PATCH_ROWS,
    ON_ROAD_GRAY_THRESHOLD,
    compute_on_road_mask,
)
from src.utils import ensure_dir, resolve_path, setup_logger


def sample_val_windows_210(
    val_ids: list[int], rollouts_dir: Path, skip_frames: int = 50, num_windows: int = 200, seed: int = 42
) -> list[tuple[int, int]]:
    """Mirror Stage 2.5 window selection: 200 val windows of post-skip length 210."""
    rng = np.random.default_rng(seed)
    eligible: list[tuple[int, int]] = []
    for ep_id in val_ids:
        with np.load(rollouts_dir / f"episode_{ep_id:05d}.npz") as d:
            ep_len = int(d["rewards"].shape[0])
        if ep_len - skip_frames >= 210:
            eligible.append((ep_id, ep_len - skip_frames))

    selected: list[tuple[int, int]] = []
    for i in range(num_windows):
        ep_id, t_post = eligible[i % len(eligible)]
        max_start = t_post - 210
        start_post = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        selected.append((ep_id, skip_frames + start_post))
    return selected


def main() -> None:
    """Compute tile histogram, on-road fractions, visual verification, and val-window stats."""
    logger = setup_logger("coverage_diagnosis")
    rollouts_dir = resolve_path("data/rollouts")
    results_dir = ensure_dir(resolve_path("results"))

    with open(resolve_path("data/splits.json"), "r", encoding="utf-8") as f:
        splits = json.load(f)
    val_ids = [int(x) for x in splits["val"]]

    max_steps = 1000
    bin_size = 25
    num_bins = max_steps // bin_size
    skip_frames = 50

    tile_counts_by_bin = np.zeros(num_bins, dtype=np.int64)
    step_counts_by_bin = np.zeros(num_bins, dtype=np.int64)
    on_road_counts_by_bin = np.zeros(num_bins, dtype=np.int64)

    post_skip_tiles_total = 0
    post_skip_tiles_lt100 = 0
    post_skip_steps_total = 0
    post_skip_on_road_total = 0

    on_road_samples: list[tuple[np.ndarray, float, int, int]] = []
    off_road_samples: list[tuple[np.ndarray, float, int, int]] = []
    ep_on_road_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    val_id_set = set(val_ids)

    rollout_files = sorted(rollouts_dir.glob("episode_*.npz"))
    for path in tqdm(rollout_files, desc="Analyzing coverage", unit="ep"):
        ep_id = int(path.stem.split("_")[-1])
        with np.load(path) as d:
            obs = d["obs"]
            rewards = d["rewards"]

        t_len = len(rewards)
        tile_mask = rewards > 0.0
        on_road, gray_frac = compute_on_road_mask(obs, threshold=ON_ROAD_GRAY_THRESHOLD)

        if ep_id in val_id_set:
            ep_on_road_cache[ep_id] = (on_road, tile_mask)

        # Collect 4 on-road and 4 off-road frames for visual check
        if ep_id < 10:
            for t_idx in range(skip_frames, t_len, 100):
                if on_road[t_idx] and len(on_road_samples) < 4:
                    on_road_samples.append((obs[t_idx].copy(), float(gray_frac[t_idx]), ep_id, t_idx))
                elif (not on_road[t_idx]) and len(off_road_samples) < 4:
                    off_road_samples.append((obs[t_idx].copy(), float(gray_frac[t_idx]), ep_id, t_idx))

        t_indices = np.arange(t_len)
        bin_ids = np.minimum(t_indices // bin_size, num_bins - 1)
        np.add.at(step_counts_by_bin, bin_ids, 1)
        np.add.at(tile_counts_by_bin, bin_ids, tile_mask.astype(np.int64))
        np.add.at(on_road_counts_by_bin, bin_ids, on_road.astype(np.int64))

        if t_len > skip_frames:
            post_tiles = tile_mask[skip_frames:]
            post_skip_tiles_total += int(post_tiles.sum())
            post_skip_tiles_lt100 += int(tile_mask[skip_frames : min(100, t_len)].sum())
            post_skip_steps_total += t_len - skip_frames
            post_skip_on_road_total += int(on_road[skip_frames:].sum())

    frac_tiles_lt100 = post_skip_tiles_lt100 / max(post_skip_tiles_total, 1)
    frac_on_road_overall = post_skip_on_road_total / max(post_skip_steps_total, 1)

    logger.info(
        "Post-skip (t>=50) tile events: total=%d | at 50<=t<100: %d (%.2f%%)",
        post_skip_tiles_total,
        post_skip_tiles_lt100,
        100.0 * frac_tiles_lt100,
    )
    logger.info(
        "Post-skip (t>=50) on-road steps (patch gray_frac >= %.2f): %d / %d (%.2f%%)",
        ON_ROAD_GRAY_THRESHOLD,
        post_skip_on_road_total,
        post_skip_steps_total,
        100.0 * frac_on_road_overall,
    )

    # Check the 200 Stage-2.5 val windows of length 210
    val_windows = sample_val_windows_210(val_ids, rollouts_dir, skip_frames=skip_frames)
    win_has_tile_full = 0
    win_has_tile_h200 = 0
    win_ge50_road = 0
    for ep_id, s_abs in val_windows:
        on_r, t_m = ep_on_road_cache[ep_id]
        if bool(np.any(t_m[s_abs : s_abs + 210])):
            win_has_tile_full += 1
        if bool(np.any(t_m[s_abs + 10 : s_abs + 210])):
            win_has_tile_h200 += 1
        if int(np.sum(on_r[s_abs : s_abs + 210])) >= 50:
            win_ge50_road += 1

    logger.info(
        "Val windows (200 x len 210): >=1 tile (full 210)=%d/200, >=1 tile (H=200)=%d/200, >=50 on-road steps=%d/200",
        win_has_tile_full,
        win_has_tile_h200,
        win_ge50_road,
    )

    # Print time-bin summary (grouped by 100 steps for concise logging + save full 25-step plot)
    on_road_rate_by_bin = on_road_counts_by_bin / np.maximum(step_counts_by_bin, 1)
    for b_start in range(0, num_bins, 4):
        s_cnt = int(step_counts_by_bin[b_start : b_start + 4].sum())
        r_cnt = int(on_road_counts_by_bin[b_start : b_start + 4].sum())
        t_cnt = int(tile_counts_by_bin[b_start : b_start + 4].sum())
        logger.info(
            "  t=[%3d,%4d): tiles=%5d | on_road=%6d/%6d (%.2f%%)",
            b_start * bin_size,
            (b_start + 4) * bin_size,
            t_cnt,
            r_cnt,
            s_cnt,
            100.0 * r_cnt / max(s_cnt, 1),
        )

    # Plot 25-step bin histogram & on-road rate
    x_centers = np.arange(num_bins) * bin_size + bin_size / 2.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.0, 6.5), sharex=True)
    ax1.bar(x_centers, tile_counts_by_bin, width=bin_size * 0.85, color="#1f77b4", alpha=0.85)
    ax1.axvline(skip_frames, color="red", linestyle="--", label="skip_frames=50")
    ax1.axvline(100, color="orange", linestyle=":", label="t=100")
    ax1.set_ylabel("Tile Events (count)")
    ax1.set_title("Baseline Rollouts (1,000 eps): Tile Events & On-Road Fraction vs Time Step t")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.bar(x_centers, 100.0 * on_road_rate_by_bin, width=bin_size * 0.85, color="#2ca02c", alpha=0.85)
    ax2.axvline(skip_frames, color="red", linestyle="--", label="skip_frames=50")
    ax2.set_xlabel("Episode Time Step t (25-step bins)")
    ax2.set_ylabel("On-Road Steps (%)")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(results_dir / "coverage_histogram.png", dpi=150)
    plt.close(fig)

    # Save 8-frame visual verification of road-gray detector
    samples = on_road_samples + off_road_samples
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.2))
    for ax, (frame, gfrac, ep_id, t_idx) in zip(axes.flat, samples):
        ax.imshow(frame)
        rect = patches.Rectangle(
            (CAR_PATCH_COLS.start, CAR_PATCH_ROWS.start),
            CAR_PATCH_COLS.stop - CAR_PATCH_COLS.start,
            CAR_PATCH_ROWS.stop - CAR_PATCH_ROWS.start,
            linewidth=1.5,
            edgecolor="yellow",
            facecolor="none",
        )
        ax.add_patch(rect)
        label = "ON-ROAD" if gfrac >= ON_ROAD_GRAY_THRESHOLD else "OFF-ROAD"
        ax.set_title(f"{label} (ep{ep_id} t={t_idx})\ngray_frac={gfrac:.3f}", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Road-Gray Detector Verification (threshold >= {ON_ROAD_GRAY_THRESHOLD})", fontsize=12)
    fig.tight_layout()
    fig.savefig(results_dir / "road_mask_verify_8.png", dpi=150)
    plt.close(fig)

    out_json = {
        "on_road_gray_threshold": ON_ROAD_GRAY_THRESHOLD,
        "post_skip_tiles_total": post_skip_tiles_total,
        "post_skip_tiles_lt100": post_skip_tiles_lt100,
        "frac_post_skip_tiles_lt100": frac_tiles_lt100,
        "post_skip_steps_total": post_skip_steps_total,
        "post_skip_on_road_total": post_skip_on_road_total,
        "frac_post_skip_on_road": frac_on_road_overall,
        "val_windows_210_count": len(val_windows),
        "val_windows_with_tile_full210": win_has_tile_full,
        "val_windows_with_tile_h200": win_has_tile_h200,
        "val_windows_ge50_on_road": win_ge50_road,
        "bins_25": [
            {
                "t_start": int(i * bin_size),
                "t_end": int((i + 1) * bin_size),
                "steps": int(step_counts_by_bin[i]),
                "tiles": int(tile_counts_by_bin[i]),
                "on_road_steps": int(on_road_counts_by_bin[i]),
                "on_road_frac": float(on_road_rate_by_bin[i]),
            }
            for i in range(num_bins)
        ],
    }
    with open(results_dir / "coverage_diagnosis.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)


if __name__ == "__main__":
    main()
