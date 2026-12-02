"""Evaluate VAE reconstruction SSE and road-pixel IoU on Round-2 and v1 val frames."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.vae import ConvVAE, resolve_device
from src.preprocess import DEFAULT_PREPROCESS_CONFIG, preprocess_frames
from src.road_utils import compute_on_road_mask, road_gray_mask
from src.utils import ensure_dir, resolve_path, setup_logger


def eval_vae_on_split(
    model: ConvVAE,
    rollouts_dir: Path,
    episode_ids: list[int],
    device: torch.device,
    batch_size: int = 256,
    collect_on_road_examples: int = 0,
) -> tuple[dict[str, float], list[tuple[np.ndarray, np.ndarray, float, int, int]]]:
    """Compute on-road/off-road SSE and road-pixel IoU on post-skip val frames."""
    skip = DEFAULT_PREPROCESS_CONFIG.skip_zoom_frames
    on_sse: list[np.ndarray] = []
    off_sse: list[np.ndarray] = []
    ious: list[float] = []
    examples: list[tuple[np.ndarray, np.ndarray, float, int, int]] = []

    for ep_id in tqdm(episode_ids, desc=f"VAE check ({rollouts_dir.name})", unit="ep"):
        with np.load(rollouts_dir / f"episode_{ep_id:05d}.npz") as d:
            obs = d["obs"]
        if len(obs) <= skip:
            continue

        obs_post = obs[skip:]
        on_road, _ = compute_on_road_mask(obs_post)
        proc = preprocess_frames(obs_post, config=DEFAULT_PREPROCESS_CONFIG, skip_zoom=False)

        x_nchw = torch.from_numpy(proc).permute(0, 3, 1, 2).float()
        recons: list[np.ndarray] = []
        sses: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(x_nchw), batch_size):
                bx = x_nchw[i : i + batch_size].to(device)
                mu, _ = model.encode(bx)
                rec = model.decode(mu)
                sse = torch.sum((rec - bx) ** 2, dim=(1, 2, 3))
                recons.append(rec.cpu().permute(0, 2, 3, 1).numpy())
                sses.append(sse.cpu().numpy())

        rec_np = np.clip(np.concatenate(recons, axis=0), 0.0, 1.0)
        sse_np = np.concatenate(sses, axis=0)

        if np.any(on_road):
            on_sse.append(sse_np[on_road])
            orig_u8 = np.rint(proc[on_road] * 255.0).clip(0, 255).astype(np.uint8)
            rec_u8 = np.rint(rec_np[on_road] * 255.0).clip(0, 255).astype(np.uint8)
            m_orig = road_gray_mask(orig_u8)
            m_rec = road_gray_mask(rec_u8)
            inter = np.sum(m_orig & m_rec, axis=(1, 2)).astype(np.float64)
            union = np.sum(m_orig | m_rec, axis=(1, 2)).astype(np.float64)
            valid = union > 0
            if np.any(valid):
                frame_ious = inter[valid] / union[valid]
                ious.extend(frame_ious.tolist())

            if collect_on_road_examples > 0 and len(examples) < collect_on_road_examples:
                on_indices = np.where(on_road)[0]
                pick_idx = int(on_indices[min(len(on_indices) // 3, len(on_indices) - 1)])
                m_o = road_gray_mask(np.rint(proc[pick_idx] * 255.0).astype(np.uint8))
                m_r = road_gray_mask(np.rint(rec_np[pick_idx] * 255.0).astype(np.uint8))
                u = float(np.sum(m_o | m_r))
                iou_val = float(np.sum(m_o & m_r) / u) if u > 0 else 1.0
                examples.append(
                    (proc[pick_idx], rec_np[pick_idx], iou_val, ep_id, skip + pick_idx)
                )

        if np.any(~on_road):
            off_sse.append(sse_np[~on_road])

    on_arr = np.concatenate(on_sse) if on_sse else np.array([float("nan")])
    off_arr = np.concatenate(off_sse) if off_sse else np.array([float("nan")])
    on_mean = float(np.mean(on_arr))
    off_mean = float(np.mean(off_arr))
    stats = {
        "on_road_frames": int(sum(len(x) for x in on_sse)),
        "off_road_frames": int(sum(len(x) for x in off_sse)),
        "on_road_sse_mean": on_mean,
        "off_road_sse_mean": off_mean,
        "on_to_off_sse_ratio": on_mean / max(off_mean, 1e-8),
        "road_pixel_iou_mean": float(np.mean(ious)) if ious else 0.0,
    }
    return stats, examples


def main() -> None:
    """Run VAE on-road check and save 8-frame on-road original-vs-recon grid."""
    parser = argparse.ArgumentParser(description="Check VAE reconstruction on on-road vs off-road frames.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/vae/vae_best.pt")
    parser.add_argument("--out-grid", type=str, default="results/vae_r2_onroad_recon.png")
    parser.add_argument("--out-json", type=str, default="results/vae_road_check.json")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    logger = setup_logger("check_vae_road")
    device = resolve_device(args.device)

    ckpt = torch.load(resolve_path(args.checkpoint), map_location=device)
    model = ConvVAE(z_dim=int(ckpt.get("z_dim", 32))).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with open(resolve_path("data/splits_v2.json"), "r", encoding="utf-8") as f:
        splits = json.load(f)

    r2_stats, examples = eval_vae_on_split(
        model, resolve_path("data/rollouts_r2"), splits["val_r2"], device, collect_on_road_examples=8
    )
    v1_stats, _ = eval_vae_on_split(
        model, resolve_path("data/rollouts"), splits["val_v1"], device, collect_on_road_examples=0
    )

    retrain_needed = (
        r2_stats["road_pixel_iou_mean"] < 0.70
        or r2_stats["on_to_off_sse_ratio"] > 2.0
    )

    logger.info(
        "R2 val: on_road_SSE=%.2f (%d frames), off_road_SSE=%.2f (%d frames), ratio=%.2fx, road_IoU=%.4f",
        r2_stats["on_road_sse_mean"],
        r2_stats["on_road_frames"],
        r2_stats["off_road_sse_mean"],
        r2_stats["off_road_frames"],
        r2_stats["on_to_off_sse_ratio"],
        r2_stats["road_pixel_iou_mean"],
    )
    logger.info(
        "V1 val: on_road_SSE=%.2f (%d frames), off_road_SSE=%.2f (%d frames), ratio=%.2fx, road_IoU=%.4f",
        v1_stats["on_road_sse_mean"],
        v1_stats["on_road_frames"],
        v1_stats["off_road_sse_mean"],
        v1_stats["off_road_frames"],
        v1_stats["on_to_off_sse_ratio"],
        v1_stats["road_pixel_iou_mean"],
    )
    logger.info(
        "Decision rule (IoU < 0.70 OR on_SSE > 2x off_SSE): trigger_retrain=%s",
        retrain_needed,
    )

    # Save 8-frame on-road original vs recon grid
    n = len(examples)
    fig, axes = plt.subplots(2, n, figsize=(2.1 * n, 4.5))
    for i, (orig, rec, iou_val, ep_id, t_idx) in enumerate(examples):
        axes[0, i].imshow(np.clip(orig, 0.0, 1.0))
        axes[0, i].set_title(f"r2 ep{ep_id} t={t_idx}\nIoU={iou_val:.3f}", fontsize=8)
        axes[0, i].axis("off")

        axes[1, i].imshow(np.clip(rec, 0.0, 1.0))
        axes[1, i].axis("off")
        if i == 0:
            axes[1, i].set_title("Recon", fontsize=9)
    fig.suptitle(
        f"VAE On-Road Check | R2 road IoU={r2_stats['road_pixel_iou_mean']:.3f}, "
        f"on/off SSE={r2_stats['on_road_sse_mean']:.1f}/{r2_stats['off_road_sse_mean']:.1f}",
        fontsize=11,
    )
    fig.tight_layout()
    out_grid = resolve_path(args.out_grid)
    ensure_dir(out_grid.parent)
    fig.savefig(out_grid, dpi=150)
    plt.close(fig)

    out_json = resolve_path(args.out_json)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(args.checkpoint),
                "r2_val": r2_stats,
                "v1_val": v1_stats,
                "trigger_retrain": retrain_needed,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
