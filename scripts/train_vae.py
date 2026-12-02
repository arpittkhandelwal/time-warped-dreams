"""Train the Ha & Schmidhuber (2018) Conv-VAE using memmap frame cache or lazy .npz fallback."""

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


def batch_uint8_to_nchw(batch_nhwc: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert a ``(B, H, W, 3)`` uint8 batch to ``(B, 3, H, W)`` float32 in [0, 1] on device."""
    return (
        torch.from_numpy(np.ascontiguousarray(batch_nhwc))
        .to(device)
        .permute(0, 3, 1, 2)
        .float()
        .div_(255.0)
    )


def open_memmap_split(
    cache_dir: Path, split_name: str
) -> tuple[np.memmap, np.ndarray, dict]:
    """Open a cached ``uint8`` memmap and its ``(N, 2)`` ``(episode_id, t)`` index."""
    meta_path = cache_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Memmap cache not found at {meta_path}. Run scripts/build_cache.py first."
        )
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    shape = tuple(int(x) for x in meta[f"{split_name}_shape"])
    dat_path = cache_dir / meta[f"{split_name}_dat"]
    idx_path = cache_dir / meta[f"{split_name}_index"]
    memmap = np.memmap(dat_path, dtype=np.uint8, mode="r", shape=shape)
    index_arr = np.load(idx_path)
    return memmap, index_arr, meta


def iter_memmap_batches(
    memmap: np.memmap,
    batch_size: int,
    shuffle: bool,
    seed: int,
    block_size: int = 512,
    blocks_per_buffer: int = 32,
) -> Iterator[np.ndarray]:
    """Yield ``(B, H, W, 3)`` uint8 batches from a memmap with block-shuffled SSD reads."""
    total_frames = memmap.shape[0]
    if not shuffle:
        for start in range(0, total_frames, batch_size):
            yield np.asarray(memmap[start : start + batch_size])
        return

    rng = np.random.default_rng(seed)
    blocks = [
        (start, min(start + block_size, total_frames))
        for start in range(0, total_frames, block_size)
    ]
    rng.shuffle(blocks)

    carryover: Optional[np.ndarray] = None
    for b_idx in range(0, len(blocks), blocks_per_buffer):
        selected = blocks[b_idx : b_idx + blocks_per_buffer]
        chunks = [np.asarray(memmap[s:e]) for s, e in selected]
        if carryover is not None and len(carryover) > 0:
            chunks.append(carryover)
            carryover = None

        buf = np.concatenate(chunks, axis=0)
        del chunks
        perm = rng.permutation(len(buf))
        buf = buf[perm]

        usable = (len(buf) // batch_size) * batch_size
        for i in range(0, usable, batch_size):
            yield buf[i : i + batch_size]

        if usable < len(buf):
            carryover = buf[usable:].copy()
        del buf

    if carryover is not None and len(carryover) > 0:
        yield carryover


def iter_lazy_batches(
    rollouts_dir: Path,
    episode_ids: list[int],
    batch_size: int,
    config: PreprocessConfig,
    shuffle: bool,
    seed: int,
    buffer_episodes: int = 8,
) -> Iterator[np.ndarray]:
    """Yield ``(B, 64, 64, 3)`` uint8 batches lazily from .npz rollouts (smoke-test path)."""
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
            buf = buf[rng.permutation(len(buf))]

        usable = (len(buf) // batch_size) * batch_size
        for i in range(0, usable, batch_size):
            yield buf[i : i + batch_size]

        if usable < len(buf):
            carryover = buf[usable:]

    if carryover is not None and len(carryover) > 0:
        yield carryover


def get_fixed_val_frames_from_cache(
    val_memmap: np.memmap, val_index: np.ndarray, num_frames: int = 8
) -> torch.Tensor:
    """Pick 8 fixed validation frames evenly across distinct val episodes from cache."""
    unique_eps = np.unique(val_index[:, 0])
    selected: list[np.ndarray] = []
    for ep_id in unique_eps:
        positions = np.where(val_index[:, 0] == ep_id)[0]
        if len(positions) < 10:
            continue
        for frac in (0.15, 0.65):
            pos = positions[int(frac * (len(positions) - 1))]
            selected.append(np.asarray(val_memmap[pos]))
            if len(selected) == num_frames:
                arr = np.stack(selected, axis=0)
                return torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)
    arr = np.stack(selected, axis=0)
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)


def get_fixed_val_frames_from_rollouts(
    rollouts_dir: Path,
    val_ids: list[int],
    config: PreprocessConfig,
    num_frames: int = 8,
) -> torch.Tensor:
    """Pick 8 fixed validation frames (post-zoom) from raw .npz files for smoke tests."""
    selected: list[np.ndarray] = []
    for ep_id in val_ids:
        with np.load(episode_path_from_id(rollouts_dir, ep_id)) as data:
            obs = data["obs"]
        proc = preprocess_frames(obs, config=config, skip_zoom=True)
        if len(proc) < 10:
            continue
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
    batch_iter: Iterator[np.ndarray],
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
        for batch_u8 in batch_iter:
            bs = batch_u8.shape[0]
            x = batch_uint8_to_nchw(batch_u8, device)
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
    parser = argparse.ArgumentParser(description="Train Conv-VAE on CarRacing frames.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs.")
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
        "--cache-dir",
        type=str,
        default="data/cache",
        help="Memmap frame cache directory (default: data/cache).",
    )
    parser.add_argument(
        "--rollouts-dir",
        type=str,
        default="data/rollouts",
        help="Directory with rollout .npz files for smoke-test fallback.",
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
        help="Optional cap on total episodes (split 90/10) using lazy .npz smoke-test path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Training random seed.")
    return parser.parse_args()


def main() -> None:
    """Run Conv-VAE training and save best checkpoint and recon grids."""
    args = parse_args()
    logger = setup_logger("train_vae")
    set_seed(args.seed)

    device = resolve_device(args.device)
    cache_dir = resolve_path(args.cache_dir)
    rollouts_dir = resolve_path(args.rollouts_dir)
    splits_path = resolve_path(args.splits_file)
    out_dir = ensure_dir(resolve_path(args.out))
    config = DEFAULT_PREPROCESS_CONFIG

    use_cache = args.max_episodes is None
    train_memmap = val_memmap = None
    train_ids: list[int] = []
    val_ids: list[int] = []
    total_train_batches: Optional[int] = None

    if use_cache:
        train_memmap, _, cache_meta = open_memmap_split(cache_dir, "train")
        val_memmap, val_index, _ = open_memmap_split(cache_dir, "val")
        total_train_batches = (train_memmap.shape[0] + args.batch_size - 1) // args.batch_size
        ref_val_frames = get_fixed_val_frames_from_cache(val_memmap, val_index, num_frames=8)
        logger.info(
            "Using memmap cache at %s (frame_stride=%s, train_frames=%d, val_frames=%d)",
            cache_dir,
            cache_meta.get("frame_stride"),
            train_memmap.shape[0],
            val_memmap.shape[0],
        )
    else:
        splits = create_or_load_splits(rollouts_dir, splits_path, config=config)
        n_val = max(1, int(round(args.max_episodes * 0.1)))
        n_train = max(1, args.max_episodes - n_val)
        train_ids = list(splits["train"])[:n_train]
        val_ids = list(splits["val"])[:n_val]
        ref_val_frames = get_fixed_val_frames_from_rollouts(
            rollouts_dir, val_ids, config=config, num_frames=8
        )
        logger.info(
            "Smoke-test lazy path active: using %d train and %d val episodes.",
            len(train_ids),
            len(val_ids),
        )

    model = ConvVAE(z_dim=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    logger.info(
        "Initialized ConvVAE on %s | parameters=%s | batch_size=%d | lr=%g | beta=%.3f",
        device,
        f"{model.count_parameters():,}",
        args.batch_size,
        args.lr,
        args.beta,
    )

    best_val_loss = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_total_sum = 0.0
        train_recon_sum = 0.0
        train_kl_sum = 0.0
        train_samples = 0

        if use_cache and train_memmap is not None:
            batch_iter = iter_memmap_batches(
                memmap=train_memmap,
                batch_size=args.batch_size,
                shuffle=True,
                seed=args.seed + epoch,
            )
        else:
            batch_iter = iter_lazy_batches(
                rollouts_dir=rollouts_dir,
                episode_ids=train_ids,
                batch_size=args.batch_size,
                config=config,
                shuffle=True,
                seed=args.seed + epoch,
            )

        for batch_u8 in tqdm(
            batch_iter,
            total=total_train_batches,
            desc=f"Epoch {epoch}/{args.epochs}",
            unit="batch",
            mininterval=5.0,
        ):
            bs = batch_u8.shape[0]
            x = batch_uint8_to_nchw(batch_u8, device)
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

        if use_cache and val_memmap is not None:
            val_iter = iter_memmap_batches(
                memmap=val_memmap,
                batch_size=args.batch_size,
                shuffle=False,
                seed=0,
            )
        else:
            val_iter = iter_lazy_batches(
                rollouts_dir=rollouts_dir,
                episode_ids=val_ids,
                batch_size=args.batch_size,
                config=config,
                shuffle=False,
                seed=0,
            )

        val_loss, val_recon, val_kl = evaluate_epoch(
            model=model,
            batch_iter=val_iter,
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
