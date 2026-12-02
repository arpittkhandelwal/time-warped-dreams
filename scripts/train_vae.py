"""Train the Ha & Schmidhuber (2018) Conv-VAE with lazy .npz frame streaming."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterator, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.vae import ConvVAE, resolve_device, vae_loss
from src.preprocess import (
    DEFAULT_PREPROCESS_CONFIG,
    PreprocessConfig,
    create_or_load_splits,
    preprocess_frames,
    preprocess_frames_uint8,
)
from src.utils import ensure_dir, resolve_path, set_seed, setup_logger


def episode_path_from_id(rollouts_dir: Path, episode_id: int) -> Path:
    """Return path to ``episode_{id:05d}.npz``."""
    return rollouts_dir / f"episode_{episode_id:05d}.npz"


def iter_lazy_batches(
    rollouts_dir: Path,
    episode_ids: list[int],
    batch_size: int,
    config: PreprocessConfig,
    shuffle: bool,
    seed: int,
    buffer_episodes: int = 8,
) -> Iterator[torch.Tensor]:
    """Yield ``(B, 3, 64, 64)`` float32 batches lazily from compressed .npz rollouts.

    Only ``buffer_episodes`` cropped/resized ``uint8`` episodes (~10 MB each) are
    held in RAM at once, avoiding loading the full dataset into memory.
    """
    rng = np.random.default_rng(seed)
    ordered_ids = list(episode_ids)
    if shuffle:
        rng.shuffle(ordered_ids)

    carryover: Optional[np.ndarray] = None

    for start in range(0, len(ordered_ids), buffer_episodes):
        chunk_ids = ordered_ids[start : start + buffer_episodes]
        chunk_frames: list[np.ndarray] = []
        if carryover is not None and len(carryover) > 0:
            chunk_frames.append(carryover)
            carryover = None

        for ep_id in chunk_ids:
            path = episode_path_from_id(rollouts_dir, ep_id)
            with np.load(path) as data:
                obs = data["obs"]
            proc_u8 = preprocess_frames_uint8(obs, config=config, skip_zoom=True)
            if len(proc_u8) > 0:
                chunk_frames.append(proc_u8)

        if not chunk_frames:
            continue

        buf = np.concatenate(chunk_frames, axis=0)
        if shuffle:
            perm = rng.permutation(len(buf))
            buf = buf[perm]

        num_full_batches = len(buf) // batch_size
        usable = num_full_batches * batch_size
        for i in range(0, usable, batch_size):
            batch_nhwc = buf[i : i + batch_size]
            batch_nchw = (
                torch.from_numpy(np.ascontiguousarray(batch_nhwc))
                .permute(0, 3, 1, 2)
                .float()
                .div_(255.0)
            )
            yield batch_nchw

        if usable < len(buf):
            carryover = buf[usable:]

    if carryover is not None and len(carryover) > 0:
        batch_nchw = (
            torch.from_numpy(np.ascontiguousarray(carryover))
            .permute(0, 3, 1, 2)
            .float()
            .div_(255.0)
        )
        yield batch_nchw


def get_fixed_val_frames(
    rollouts_dir: Path,
    val_ids: list[int],
    config: PreprocessConfig,
    num_frames: int = 8,
) -> torch.Tensor:
    """Collect 8 fixed validation frames (post-zoom) for epoch-by-epoch recon grids."""
    selected: list[np.ndarray] = []
    for ep_id in val_ids:
        with np.load(episode_path_from_id(rollouts_dir, ep_id)) as data:
            obs = data["obs"]
        proc = preprocess_frames(obs, config=config, skip_zoom=True)
        if len(proc) < 10:
            continue
        # Pick 2 well-spaced frames per episode across the first 4 val episodes
        for frac in (0.15, 0.65):
            idx = int(frac * (len(proc) - 1))
            selected.append(proc[idx])
            if len(selected) == num_frames:
                arr = np.stack(selected, axis=0)
                return torch.from_numpy(arr).permute(0, 3, 1, 2).float()

    arr = np.stack(selected, axis=0)
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float()


def save_recon_grid(
    model: ConvVAE,
    ref_frames: torch.Tensor,
    device: torch.device,
    out_path: Path,
    epoch: int,
) -> None:
    """Save a 2x8 comparison grid (top: originals, bottom: reconstructions)."""
    model.eval()
    with torch.no_grad():
        x = ref_frames.to(device)
        mu, _ = model.encode(x)
        recon = model.decode(mu).cpu().permute(0, 2, 3, 1).numpy()

    orig = ref_frames.permute(0, 2, 3, 1).numpy()
    n = len(orig)

    fig, axes = plt.subplots(2, n, figsize=(2.0 * n, 4.2))
    for i in range(n):
        axes[0, i].imshow(np.clip(orig[i], 0.0, 1.0))
        axes[0, i].axis("off")
        if i == 0:
            axes[0, i].set_title("Original", fontsize=10)

        axes[1, i].imshow(np.clip(recon[i], 0.0, 1.0))
        axes[1, i].axis("off")
        if i == 0:
            axes[1, i].set_title("Recon", fontsize=10)

    fig.suptitle(f"Conv-VAE Reconstruction | Epoch {epoch}", fontsize=12)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_epoch(
    model: ConvVAE,
    rollouts_dir: Path,
    val_ids: list[int],
    batch_size: int,
    config: PreprocessConfig,
    beta: float,
    free_bits: float,
    device: torch.device,
) -> tuple[float, float, float]:
    """Compute sample-weighted validation total, recon, and KL losses."""
    model.eval()
    total_sum = 0.0
    recon_sum = 0.0
    kl_sum = 0.0
    num_samples = 0

    with torch.no_grad():
        for batch in iter_lazy_batches(
            rollouts_dir=rollouts_dir,
            episode_ids=val_ids,
            batch_size=batch_size,
            config=config,
            shuffle=False,
            seed=0,
        ):
            bs = batch.shape[0]
            x = batch.to(device)
            recon, mu, logvar = model(x)
            loss, recon_loss, kl_loss = vae_loss(
                recon, x, mu, logvar, beta=beta, free_bits=free_bits
            )
            total_sum += float(loss.item()) * bs
            recon_sum += float(recon_loss.item()) * bs
            kl_sum += float(kl_loss.item()) * bs
            num_samples += bs

    return (
        total_sum / num_samples,
        recon_sum / num_samples,
        kl_sum / num_samples,
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Conv-VAE training."""
    parser = argparse.ArgumentParser(description="Train Conv-VAE on CarRacing rollouts.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate.")
    parser.add_argument("--beta", type=float, default=1.0, help="KL weight (beta).")
    parser.add_argument(
        "--free-bits",
        type=float,
        default=0.0,
        help="Optional per-dim KL floor in nats (0.0 disables).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device: auto, mps, cpu, or cuda (default: auto).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="checkpoints/vae",
        help="Checkpoint and recon grid output directory (default: checkpoints/vae).",
    )
    parser.add_argument(
        "--rollouts-dir",
        type=str,
        default="data/rollouts",
        help="Directory with rollout .npz files (default: data/rollouts).",
    )
    parser.add_argument(
        "--splits-file",
        type=str,
        default="data/splits.json",
        help="Episode train/val split JSON path (default: data/splits.json).",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional cap on total episodes (split 90/10) for smoke tests.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Training random seed.")
    return parser.parse_args()


def main() -> None:
    """Run Conv-VAE training and save best checkpoint and recon grids."""
    args = parse_args()
    logger = setup_logger("train_vae")
    set_seed(args.seed)

    device = resolve_device(args.device)
    rollouts_dir = resolve_path(args.rollouts_dir)
    splits_path = resolve_path(args.splits_file)
    out_dir = ensure_dir(resolve_path(args.out))
    config = DEFAULT_PREPROCESS_CONFIG

    splits = create_or_load_splits(rollouts_dir, splits_path, config=config)
    train_ids: list[int] = list(splits["train"])
    val_ids: list[int] = list(splits["val"])

    if args.max_episodes is not None:
        n_val = max(1, int(round(args.max_episodes * 0.1)))
        n_train = max(1, args.max_episodes - n_val)
        train_ids = train_ids[:n_train]
        val_ids = val_ids[:n_val]
        logger.info(
            "Smoke-test cap active: using %d train and %d val episodes.",
            len(train_ids),
            len(val_ids),
        )

    model = ConvVAE(z_dim=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    logger.info(
        "Initialized ConvVAE on %s | parameters=%s | beta=%.3f | free_bits=%.3f",
        device,
        f"{model.count_parameters():,}",
        args.beta,
        args.free_bits,
    )

    ref_val_frames = get_fixed_val_frames(rollouts_dir, val_ids, config=config, num_frames=8)
    best_val_loss = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_total_sum = 0.0
        train_recon_sum = 0.0
        train_kl_sum = 0.0
        train_samples = 0

        batch_iter = iter_lazy_batches(
            rollouts_dir=rollouts_dir,
            episode_ids=train_ids,
            batch_size=args.batch_size,
            config=config,
            shuffle=True,
            seed=args.seed + epoch,
        )

        for batch in tqdm(batch_iter, desc=f"Epoch {epoch}/{args.epochs}", unit="batch"):
            bs = batch.shape[0]
            x = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            recon, mu, logvar = model(x)
            loss, recon_loss, kl_loss = vae_loss(
                recon, x, mu, logvar, beta=args.beta, free_bits=args.free_bits
            )
            loss.backward()
            optimizer.step()

            train_total_sum += float(loss.item()) * bs
            train_recon_sum += float(recon_loss.item()) * bs
            train_kl_sum += float(kl_loss.item()) * bs
            train_samples += bs

        train_loss = train_total_sum / train_samples
        train_recon = train_recon_sum / train_samples
        train_kl = train_kl_sum / train_samples

        val_loss, val_recon, val_kl = evaluate_epoch(
            model=model,
            rollouts_dir=rollouts_dir,
            val_ids=val_ids,
            batch_size=args.batch_size,
            config=config,
            beta=args.beta,
            free_bits=args.free_bits,
            device=device,
        )
        elapsed = time.perf_counter() - t0

        grid_path = out_dir / f"recon_epoch_{epoch:03d}.png"
        save_recon_grid(model, ref_val_frames, device, grid_path, epoch=epoch)

        logger.info(
            "Epoch %d/%d (%.2fs) | train: total=%.2f recon=%.2f kl=%.2f | "
            "val: total=%.2f recon=%.2f kl=%.2f",
            epoch,
            args.epochs,
            elapsed,
            train_loss,
            train_recon,
            train_kl,
            val_loss,
            val_recon,
            val_kl,
        )

        history.append(
            {
                "epoch": float(epoch),
                "elapsed_s": elapsed,
                "train_loss": train_loss,
                "train_recon": train_recon,
                "train_kl": train_kl,
                "val_loss": val_loss,
                "val_recon": val_recon,
                "val_kl": val_kl,
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = out_dir / "vae_best.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_recon": val_recon,
                    "val_kl": val_kl,
                    "z_dim": 32,
                    "beta": args.beta,
                    "free_bits": args.free_bits,
                },
                ckpt_path,
            )
            logger.info("Saved new best checkpoint -> %s (val_loss=%.2f)", ckpt_path, val_loss)

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
