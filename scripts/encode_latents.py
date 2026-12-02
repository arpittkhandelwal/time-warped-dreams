"""Encode all CarRacing rollout episodes into latent (mu, logvar) trajectories and evaluate val."""

from __future__ import annotations

import argparse
import heapq
import json
import os
import sys
from pathlib import Path
from typing import Optional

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
from src.preprocess import DEFAULT_PREPROCESS_CONFIG, extract_episode_id, preprocess_frames
from src.utils import ensure_dir, resolve_path, setup_logger


def encode_episode_frames(
    model: ConvVAE,
    obs: np.ndarray,
    batch_size: int,
    device: torch.device,
    compute_recon_errors: bool = False,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Preprocess and encode all frames in an episode into ``(mu, logvar, frame_sse)``."""
    # Keep all T frames when encoding latents; skip_zoom=False
    proc = preprocess_frames(obs, config=DEFAULT_PREPROCESS_CONFIG, skip_zoom=False)
    tensor_nchw = torch.from_numpy(proc).permute(0, 3, 1, 2).float()

    mus: list[np.ndarray] = []
    logvars: list[np.ndarray] = []
    sses: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(tensor_nchw), batch_size):
            batch = tensor_nchw[i : i + batch_size].to(device)
            mu, logvar = model.encode(batch)
            mus.append(mu.cpu().numpy().astype(np.float32, copy=False))
            logvars.append(logvar.cpu().numpy().astype(np.float32, copy=False))
            if compute_recon_errors:
                recon = model.decode(mu)
                sse = torch.sum((recon - batch) ** 2, dim=(1, 2, 3))
                sses.append(sse.cpu().numpy().astype(np.float32, copy=False))

    sse_arr = np.concatenate(sses, axis=0) if compute_recon_errors else None
    return np.concatenate(mus, axis=0), np.concatenate(logvars, axis=0), sse_arr


def save_worst_recon_grid(
    model: ConvVAE,
    worst_items: list[tuple[float, Path, int]],
    device: torch.device,
    out_path: Path,
) -> None:
    """Save 2x8 comparison grid for the 8 val frames with highest reconstruction error."""
    worst_sorted = sorted(worst_items, key=lambda item: item[0], reverse=True)
    originals: list[np.ndarray] = []
    labels: list[str] = []

    for sse, ep_path, t_idx in worst_sorted:
        with np.load(ep_path) as data:
            frame = data["obs"][t_idx]
        proc = preprocess_frames(frame, config=DEFAULT_PREPROCESS_CONFIG, skip_zoom=False)
        originals.append(proc)
        labels.append(f"ep{extract_episode_id(ep_path)} t={t_idx}\nSSE={sse:.1f}")

    orig_arr = np.stack(originals, axis=0)
    x = torch.from_numpy(orig_arr).permute(0, 3, 1, 2).float().to(device)
    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(x)
        recon_arr = model.decode(mu).cpu().permute(0, 2, 3, 1).numpy()

    n = len(originals)
    fig, axes = plt.subplots(2, n, figsize=(2.1 * n, 4.6))
    for i in range(n):
        axes[0, i].imshow(np.clip(orig_arr[i], 0.0, 1.0))
        axes[0, i].set_title(labels[i], fontsize=8)
        axes[0, i].axis("off")

        axes[1, i].imshow(np.clip(recon_arr[i], 0.0, 1.0))
        axes[1, i].axis("off")
        if i == 0:
            axes[1, i].set_title("Recon", fontsize=9)

    fig.suptitle("Top 8 Highest-Error Validation Reconstructions", fontsize=12)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for latent trajectory encoding."""
    parser = argparse.ArgumentParser(
        description="Encode all CarRacing rollouts using a trained Conv-VAE checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/vae/vae_best.pt",
        help="Path to Conv-VAE checkpoint (default: checkpoints/vae/vae_best.pt).",
    )
    parser.add_argument(
        "--rollouts-dir",
        type=str,
        default="data/rollouts",
        help="Input directory of raw rollout .npz files (default: data/rollouts).",
    )
    parser.add_argument(
        "--splits-file",
        type=str,
        default="data/splits.json",
        help="Episode train/val split JSON path for val diagnostics (default: data/splits.json).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/latents",
        help="Output directory for latent .npz files (default: data/latents).",
    )
    parser.add_argument(
        "--worst-out",
        type=str,
        default="checkpoints/vae/recon_worst_val.png",
        help="Output PNG for top-8 highest reconstruction error val frames.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Inference batch size per episode (default: 256).",
    )
    parser.add_argument(
        "--steer-threshold",
        type=float,
        default=0.5,
        help="Threshold on |steer| for sharp_steer event label (default: 0.5).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device: auto, mps, cpu, or cuda (default: auto).",
    )
    return parser.parse_args()


def main() -> None:
    """Encode all episodes and report val-set latent stats, KL collapse, and worst recon grid."""
    args = parse_args()
    logger = setup_logger("encode_latents")
    device = resolve_device(args.device)

    ckpt_path = resolve_path(args.checkpoint)
    rollouts_dir = resolve_path(args.rollouts_dir)
    out_dir = ensure_dir(resolve_path(args.out))
    val_id_set: set[int] = set()
    if args.splits_file:
        splits_path = resolve_path(args.splits_file)
        if splits_path.exists():
            with open(splits_path, "r", encoding="utf-8") as f:
                val_id_set = {int(x) for x in json.load(f).get("val", [])}

    ckpt = torch.load(ckpt_path, map_location=device)
    z_dim = int(ckpt.get("z_dim", 32))
    model = ConvVAE(z_dim=z_dim).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info(
        "Loaded checkpoint %s (epoch=%s, val_recon=%.2f, val_kl=%.2f) onto %s",
        ckpt_path,
        ckpt.get("epoch"),
        float(ckpt.get("val_recon", float("nan"))),
        float(ckpt.get("val_kl", float("nan"))),
        device,
    )

    rollout_files = sorted(rollouts_dir.glob("*.npz"))
    if not rollout_files:
        raise FileNotFoundError(f"No .npz files found in {rollouts_dir}")

    skip_frames = int(DEFAULT_PREPROCESS_CONFIG.skip_zoom_frames)

    # Track global post-zoom stats and val-set post-zoom stats separately
    val_frames = 0
    val_mu_sum = np.zeros(z_dim, dtype=np.float64)
    val_mu_sq_sum = np.zeros(z_dim, dtype=np.float64)
    val_kl_sum = np.zeros(z_dim, dtype=np.float64)
    val_sse_sum = 0.0
    # Min-heap of (sse, ep_id, path, t_idx) keeping top-8 worst val frames
    worst_heap: list[tuple[float, int, Path, int]] = []
    total_bytes = 0

    for path in tqdm(rollout_files, desc="Encoding rollouts", unit="ep"):
        ep_id = extract_episode_id(path)
        is_val = ep_id in val_id_set

        with np.load(path) as data:
            obs = data["obs"]
            actions = data["actions"].astype(np.float32, copy=False)
            rewards = data["rewards"].astype(np.float32, copy=False)
            dones = data["dones"].astype(bool, copy=False)

        mu, logvar, sse_arr = encode_episode_frames(
            model=model,
            obs=obs,
            batch_size=args.batch_size,
            device=device,
            compute_recon_errors=is_val,
        )

        # Event labels for later Neural CDE step-size correlation analysis
        tile_event = (rewards > 0.0).astype(bool)
        sharp_steer = (np.abs(actions[:, 0]) > args.steer_threshold).astype(bool)

        out_path = out_dir / path.name
        tmp_path = out_dir / f".tmp_{path.name}.{os.getpid()}.npz"
        with open(tmp_path, "wb") as f:
            np.savez_compressed(
                f,
                mu=mu,
                logvar=logvar,
                actions=actions,
                rewards=rewards,
                dones=dones,
                tile_event=tile_event,
                sharp_steer=sharp_steer,
                skip_frames=np.int32(skip_frames),
                steer_threshold=np.float32(args.steer_threshold),
            )
        os.replace(tmp_path, out_path)
        total_bytes += out_path.stat().st_size

        if is_val and len(mu) > skip_frames:
            mu_eval = mu[skip_frames:].astype(np.float64)
            lv_eval = logvar[skip_frames:].astype(np.float64)
            val_frames += len(mu_eval)
            val_mu_sum += mu_eval.sum(axis=0)
            val_mu_sq_sum += np.square(mu_eval).sum(axis=0)
            kl_per_frame = -0.5 * (1.0 + lv_eval - np.square(mu_eval) - np.exp(lv_eval))
            val_kl_sum += kl_per_frame.sum(axis=0)

            if sse_arr is not None:
                sse_eval = sse_arr[skip_frames:]
                val_sse_sum += float(np.sum(sse_eval, dtype=np.float64))
                top_k = min(8, len(sse_eval))
                top_local = np.argpartition(sse_eval, -top_k)[-top_k:]
                for local_idx in top_local:
                    t_idx = int(local_idx) + skip_frames
                    err = float(sse_eval[local_idx])
                    entry = (err, ep_id, path, t_idx)
                    if len(worst_heap) < 8:
                        heapq.heappush(worst_heap, entry)
                    elif err > worst_heap[0][0]:
                        heapq.heapreplace(worst_heap, entry)

    logger.info(
        "Encoded %d episodes -> %s (total size: %.2f MB)",
        len(rollout_files),
        out_dir,
        total_bytes / (1024.0 * 1024.0),
    )

    if val_frames > 0:
        val_mu_mean = val_mu_sum / val_frames
        val_mu_std = np.sqrt(
            np.maximum(val_mu_sq_sum / val_frames - np.square(val_mu_mean), 0.0)
        )
        val_kl_mean = val_kl_sum / val_frames
        collapsed_dims = np.where(val_kl_mean < 0.05)[0].tolist()

        logger.info(
            "Validation set summary (post-zoom frames=%d): mean_recon_SSE=%.2f, total_mean_KL=%.2f",
            val_frames,
            val_sse_sum / val_frames,
            float(val_kl_mean.sum()),
        )
        for dim in range(z_dim):
            logger.info(
                "  val z[%02d]: mean=%+.4f  std=%.4f  mean_KL=%.4f",
                dim,
                val_mu_mean[dim],
                val_mu_std[dim],
                val_kl_mean[dim],
            )
        logger.info(
            "Val dims with mean_KL < 0.05: count=%d, dims=%s",
            len(collapsed_dims),
            collapsed_dims if collapsed_dims else "None",
        )

        if worst_heap:
            worst_out = resolve_path(args.worst_out)
            worst_items = [(err, p, t) for err, _, p, t in worst_heap]
            save_worst_recon_grid(model, worst_items, device, worst_out)
            logger.info("Saved worst-8 validation reconstructions -> %s", worst_out)


if __name__ == "__main__":
    main()
