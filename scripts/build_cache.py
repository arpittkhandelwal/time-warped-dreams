"""Precompute cropped & resized 64x64 uint8 memmap frame caches per split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (
    DEFAULT_PREPROCESS_CONFIG,
    PreprocessConfig,
    create_or_load_splits,
    preprocess_frames_uint8,
)
from src.utils import ensure_dir, resolve_path, setup_logger


def episode_path_from_id(rollouts_dir: Path, episode_id: int) -> Path:
    """Return path to ``episode_{id:05d}.npz``."""
    return rollouts_dir / f"episode_{episode_id:05d}.npz"


def count_split_frames(
    rollouts_dir: Path,
    episode_ids: list[int],
    skip_zoom_frames: int,
    frame_stride: int,
) -> tuple[int, list[int]]:
    """Count total cached frames for a split without decoding image arrays."""
    counts: list[int] = []
    for ep_id in episode_ids:
        path = episode_path_from_id(rollouts_dir, ep_id)
        with np.load(path) as data:
            ep_len = int(data["rewards"].shape[0])
        if ep_len <= skip_zoom_frames:
            counts.append(0)
        else:
            n_frames = len(range(skip_zoom_frames, ep_len, frame_stride))
            counts.append(n_frames)
    return sum(counts), counts


def build_split_memmap(
    split_name: str,
    episode_ids: list[int],
    rollouts_dir: Path,
    out_dir: Path,
    config: PreprocessConfig,
    frame_stride: int,
) -> tuple[tuple[int, int, int, int], int]:
    """Build ``<split>_frames.dat`` uint8 memmap and ``<split>_index.npy``."""
    total_frames, _ = count_split_frames(
        rollouts_dir=rollouts_dir,
        episode_ids=episode_ids,
        skip_zoom_frames=config.skip_zoom_frames,
        frame_stride=frame_stride,
    )
    h, w = config.resize_size
    shape = (total_frames, h, w, 3)

    dat_path = out_dir / f"{split_name}_frames.dat"
    idx_path = out_dir / f"{split_name}_index.npy"

    memmap = np.memmap(dat_path, dtype=np.uint8, mode="w+", shape=shape)
    index_arr = np.empty((total_frames, 2), dtype=np.int32)

    offset = 0
    for ep_id in tqdm(episode_ids, desc=f"Caching {split_name}", unit="ep"):
        path = episode_path_from_id(rollouts_dir, ep_id)
        with np.load(path) as data:
            obs = data["obs"]

        if len(obs) <= config.skip_zoom_frames:
            continue

        timesteps = np.arange(config.skip_zoom_frames, len(obs), frame_stride, dtype=np.int32)
        sub_obs = obs[timesteps]
        proc_u8 = preprocess_frames_uint8(sub_obs, config=config, skip_zoom=False)

        n = len(proc_u8)
        memmap[offset : offset + n] = proc_u8
        index_arr[offset : offset + n, 0] = ep_id
        index_arr[offset : offset + n, 1] = timesteps
        offset += n

    memmap.flush()
    del memmap
    np.save(idx_path, index_arr)
    return shape, dat_path.stat().st_size


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building the memmap frame cache."""
    parser = argparse.ArgumentParser(
        description="Preprocess and cache 64x64 uint8 frames into split memmaps."
    )
    parser.add_argument(
        "--rollouts-dir",
        type=str,
        default="data/rollouts",
        help="Input directory with raw rollout .npz files (default: data/rollouts).",
    )
    parser.add_argument(
        "--splits-file",
        type=str,
        default="data/splits.json",
        help="Episode split JSON path (default: data/splits.json).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/cache",
        help="Output directory for memmap cache and indices (default: data/cache).",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Temporal subsampling stride after skipping zoom frames (default: 1).",
    )
    return parser.parse_args()


def main() -> None:
    """Build train and val memmap caches plus frame->(episode_id, t) indices."""
    args = parse_args()
    if args.frame_stride < 1:
        raise ValueError("--frame-stride must be >= 1")

    logger = setup_logger("build_cache")
    t0 = time.perf_counter()

    config = DEFAULT_PREPROCESS_CONFIG
    rollouts_dir = resolve_path(args.rollouts_dir)
    splits_path = resolve_path(args.splits_file)
    out_dir = ensure_dir(resolve_path(args.out))

    splits = create_or_load_splits(rollouts_dir, splits_path, config=config)
    train_ids: list[int] = list(splits["train"])
    val_ids: list[int] = list(splits["val"])

    logger.info(
        "Building memmap cache (crop=%d, size=%s, skip=%d, frame_stride=%d) -> %s",
        config.crop_bottom_rows,
        config.resize_size,
        config.skip_zoom_frames,
        args.frame_stride,
        out_dir,
    )

    train_shape, train_bytes = build_split_memmap(
        "train", train_ids, rollouts_dir, out_dir, config, args.frame_stride
    )
    val_shape, val_bytes = build_split_memmap(
        "val", val_ids, rollouts_dir, out_dir, config, args.frame_stride
    )

    meta = {
        "frame_stride": args.frame_stride,
        "crop_bottom_rows": config.crop_bottom_rows,
        "resize_size": list(config.resize_size),
        "skip_zoom_frames": config.skip_zoom_frames,
        "train_shape": list(train_shape),
        "val_shape": list(val_shape),
        "train_dat": "train_frames.dat",
        "val_dat": "val_frames.dat",
        "train_index": "train_index.npy",
        "val_index": "val_index.npy",
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    elapsed = time.perf_counter() - t0
    total_gb = (train_bytes + val_bytes) / (1024.0 ** 3)
    logger.info(
        "Cache built in %.2fs | train=%s val=%s | total size=%.2f GB",
        elapsed,
        train_shape,
        val_shape,
        total_gb,
    )


if __name__ == "__main__":
    main()
