"""Check Round-2 follower on-road coverage by 100-step bin, stricter threshold, and t>=500."""

from __future__ import annotations

import json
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

from src.road_utils import compute_on_road_mask
from src.utils import ensure_dir, resolve_path, setup_logger


def main() -> None:
    """Compute Round-2 per-mode 100-step on-road curves and validate road heuristic."""
    logger = setup_logger("check_r2_follower")
    r2_dir = resolve_path("data/rollouts_r2")
    results_dir = ensure_dir(resolve_path("results"))

    with open(r2_dir / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    ep_modes: dict[str, str] = manifest["episodes"]

    modes = ("follower", "follower_kick", "smoothed_random")
    steps_by_mode = {m: np.zeros(10, dtype=np.int64) for m in modes}
    road25_by_mode = {m: np.zeros(10, dtype=np.int64) for m in modes}
    road50_by_mode = {m: np.zeros(10, dtype=np.int64) for m in modes}

    follower_lost_ge500 = 0
    follower_total = 0
    sample_frames_ge500: list[tuple[np.ndarray, float, str, int]] = []

    for fname, mode in tqdm(sorted(ep_modes.items()), desc="Checking R2", unit="ep"):
        with np.load(r2_dir / fname) as d:
            obs = d["obs"]

        on25, gfrac = compute_on_road_mask(obs, threshold=0.25)
        on50 = gfrac >= 0.50
        t_len = len(obs)
        t_idx = np.arange(t_len)
        bins = np.minimum(t_idx // 100, 9)

        np.add.at(steps_by_mode[mode], bins, 1)
        np.add.at(road25_by_mode[mode], bins, on25.astype(np.int64))
        np.add.at(road50_by_mode[mode], bins, on50.astype(np.int64))

        if mode == "follower":
            follower_total += 1
            if t_len > 500:
                frac_ge500 = float(on25[500:].mean())
                if frac_ge500 < 0.10:
                    follower_lost_ge500 += 1
            if len(sample_frames_ge500) < 8 and t_len > 600:
                pick_t = 550 + len(sample_frames_ge500) * 50
                if pick_t < t_len:
                    sample_frames_ge500.append(
                        (obs[pick_t].copy(), float(gfrac[pick_t]), Path(fname).stem, pick_t)
                    )

    for mode in modes:
        tot_s = int(steps_by_mode[mode].sum())
        tot_25 = int(road25_by_mode[mode].sum())
        tot_50 = int(road50_by_mode[mode].sum())
        s_lt500 = int(steps_by_mode[mode][:5].sum())
        r25_lt500 = int(road25_by_mode[mode][:5].sum())
        r50_lt500 = int(road50_by_mode[mode][:5].sum())

        logger.info(
            "=== Mode %s | overall (>=0.25)=%.2f%%, (>=0.50)=%.2f%% | t<500 (>=0.25)=%.2f%%, (>=0.50)=%.2f%% ===",
            mode,
            100.0 * tot_25 / max(tot_s, 1),
            100.0 * tot_50 / max(tot_s, 1),
            100.0 * r25_lt500 / max(s_lt500, 1),
            100.0 * r50_lt500 / max(s_lt500, 1),
        )
        for b in range(10):
            s = int(steps_by_mode[mode][b])
            r25 = int(road25_by_mode[mode][b])
            r50 = int(road50_by_mode[mode][b])
            logger.info(
                "  t=[%3d,%4d): >=0.25: %5.2f%% | >=0.50: %5.2f%% (n=%d)",
                b * 100,
                (b + 1) * 100,
                100.0 * r25 / max(s, 1),
                100.0 * r50 / max(s, 1),
                s,
            )

    lost_frac = follower_lost_ge500 / max(follower_total, 1)
    logger.info(
        "Follower episodes with on-road fraction < 10%% in t>=500: %d / %d (%.2f%%)",
        follower_lost_ge500,
        follower_total,
        100.0 * lost_frac,
    )

    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.2))
    for ax, (frame, gf, stem, t_p) in zip(axes.flat, sample_frames_ge500):
        ax.imshow(frame)
        ax.set_title(f"{stem} t={t_p}\ngray_frac={gf:.3f}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Round-2 Follower Samples at t in [500, 1000)", fontsize=12)
    fig.tight_layout()
    out_png = results_dir / "r2_follower_t500_samples.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    logger.info("Saved 8 follower t>=500 samples -> %s", out_png)


if __name__ == "__main__":
    main()
