"""Encode all CarRacing rollout episodes into latent (mu, logvar) trajectories."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.vae import ConvVAE, resolve_device
from src.preprocess import DEFAULT_PREPROCESS_CONFIG, preprocess_frames
from src.utils import ensure_dir, resolve_path, setup_logger


def encode_episode_frames(
    model: ConvVAE,
    obs: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Preprocess and encode all frames in an episode into ``(mu, logvar)`` float32."""
    # Keep all T frames when encoding latents; skip_zoom=False
    proc = preprocess_frames(obs, config=DEFAULT_PREPROCESS_CONFIG, skip_zoom=False)
    tensor_nchw = torch.from_numpy(proc).permute(0, 3, 1, 2).float()

    mus: list[np.ndarray] = []
    logvars: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(tensor_nchw), batch_size):
            batch = tensor_nchw[i : i + batch_size].to(device)
            mu, logvar = model.encode(batch)
            mus.append(mu.cpu().numpy().astype(np.float32, copy=False))
            logvars.append(logvar.cpu().numpy().astype(np.float32, copy=False))

    return np.concatenate(mus, axis=0), np.concatenate(logvars, axis=0)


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
        "--out",
        type=str,
        default="data/latents",
        help="Output directory for latent .npz files (default: data/latents).",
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
    """Encode all episodes and report per-dimension latent stats & disk size."""
    args = parse_args()
    logger = setup_logger("encode_latents")
    device = resolve_device(args.device)

    ckpt_path = resolve_path(args.checkpoint)
    rollouts_dir = resolve_path(args.rollouts_dir)
    out_dir = ensure_dir(resolve_path(args.out))

    ckpt = torch.load(ckpt_path, map_location=device)
    z_dim = int(ckpt.get("z_dim", 32))
    model = ConvVAE(z_dim=z_dim).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info("Loaded checkpoint %s (epoch=%s) onto %s", ckpt_path, ckpt.get("epoch"), device)

    rollout_files = sorted(rollouts_dir.glob("*.npz"))
    if not rollout_files:
        raise FileNotFoundError(f"No .npz files found in {rollouts_dir}")

    skip_frames = int(DEFAULT_PREPROCESS_CONFIG.skip_zoom_frames)

    # Running accumulators in float64 for global per-dimension posterior diagnostics
    total_frames = 0
    mu_sum = np.zeros(z_dim, dtype=np.float64)
    mu_sq_sum = np.zeros(z_dim, dtype=np.float64)
    kl_sum = np.zeros(z_dim, dtype=np.float64)
    total_bytes = 0

    for path in tqdm(rollout_files, desc="Encoding rollouts", unit="ep"):
        with np.load(path) as data:
            obs = data["obs"]
            actions = data["actions"].astype(np.float32, copy=False)
            rewards = data["rewards"].astype(np.float32, copy=False)
            dones = data["dones"].astype(bool, copy=False)

        mu, logvar = encode_episode_frames(
            model=model, obs=obs, batch_size=args.batch_size, device=device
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

        # Exclude initial zoom-in frames from posterior collapse diagnostics
        eval_slice = slice(skip_frames, None) if len(mu) > skip_frames else slice(0, None)
        mu_eval = mu[eval_slice].astype(np.float64)
        lv_eval = logvar[eval_slice].astype(np.float64)
        total_frames += len(mu_eval)
        mu_sum += mu_eval.sum(axis=0)
        mu_sq_sum += np.square(mu_eval).sum(axis=0)
        kl_per_frame = -0.5 * (1.0 + lv_eval - np.square(mu_eval) - np.exp(lv_eval))
        kl_sum += kl_per_frame.sum(axis=0)

    mu_mean = mu_sum / total_frames
    mu_std = np.sqrt(np.maximum(mu_sq_sum / total_frames - np.square(mu_mean), 0.0))
    kl_mean = kl_sum / total_frames
    collapsed_dims = np.where(kl_mean < 0.05)[0].tolist()

    logger.info(
        "Encoded %d episodes -> %s (total size: %.2f MB)",
        len(rollout_files),
        out_dir,
        total_bytes / (1024.0 * 1024.0),
    )
    logger.info("Per-dimension latent stats (post-zoom frames=%d):", total_frames)
    for dim in range(z_dim):
        logger.info(
            "  z[%02d]: mean=%+.4f  std=%.4f  mean_KL=%.4f",
            dim,
            mu_mean[dim],
            mu_std[dim],
            kl_mean[dim],
        )
    logger.info(
        "Potential posterior collapse dims (mean_KL < 0.05): %s",
        collapsed_dims if collapsed_dims else "None",
    )


if __name__ == "__main__":
    main()
