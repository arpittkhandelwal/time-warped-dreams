"""Frame preprocessing configuration, transforms, and episode train/val splits."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import ensure_dir, resolve_path, setup_logger


@dataclass(frozen=True)
class PreprocessConfig:
    """Single source of truth for frame preprocessing and dataset splitting."""

    # Bottom black HUD/indicator bar is 12 rows (rows 84..95 of 96)
    crop_bottom_rows: int = 12
    # Ha & Schmidhuber (2018) Conv-VAE input resolution (H, W)
    resize_size: tuple[int, int] = (64, 64)
    # Initial CarRacing camera zoom-in frames (~50 frames) skipped for VAE training only
    skip_zoom_frames: int = 50
    # Reproducible episode-level train/val split
    split_seed: int = 42
    num_train_episodes: int = 900
    num_val_episodes: int = 100


DEFAULT_PREPROCESS_CONFIG = PreprocessConfig()


def preprocess_frames(
    frames: np.ndarray,
    config: PreprocessConfig = DEFAULT_PREPROCESS_CONFIG,
    skip_zoom: bool = False,
) -> np.ndarray:
    """Crop HUD rows, optionally skip zoom-in frames, resize to 64x64, scale to [0, 1].

    Args:
        frames: uint8 or float array of shape ``(T, H, W, 3)`` (or ``(H, W, 3)``).
        config: Preprocessing constants.
        skip_zoom: If True, drop the first ``config.skip_zoom_frames`` frames
            (used during VAE training, disabled when encoding full rollouts).

    Returns:
        ``float32`` array in ``[0, 1]`` of shape ``(T', 64, 64, 3)``.
    """
    single_frame = frames.ndim == 3
    if single_frame:
        frames = frames[np.newaxis, ...]

    if skip_zoom and config.skip_zoom_frames > 0:
        if len(frames) > config.skip_zoom_frames:
            frames = frames[config.skip_zoom_frames :]
        else:
            frames = frames[:0]

    if len(frames) == 0:
        h, w = config.resize_size
        return np.empty((0, h, w, 3), dtype=np.float32)

    if config.crop_bottom_rows > 0:
        frames = frames[:, : frames.shape[1] - config.crop_bottom_rows, :, :]

    # Resize on CPU with bilinear antialiasing -> NCHW float32 in [0, 1] -> NHWC
    tensor = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float()
    if frames.dtype == np.uint8:
        tensor.div_(255.0)
    resized = F.interpolate(
        tensor,
        size=config.resize_size,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    out = resized.clamp_(0.0, 1.0).permute(0, 2, 3, 1).numpy().astype(np.float32)
    return out[0] if single_frame else out


def preprocess_frames_uint8(
    frames: np.ndarray,
    config: PreprocessConfig = DEFAULT_PREPROCESS_CONFIG,
    skip_zoom: bool = False,
) -> np.ndarray:
    """Same crop/skip/resize as ``preprocess_frames`` but returned as ``uint8`` for low-RAM buffering."""
    processed = preprocess_frames(frames, config=config, skip_zoom=skip_zoom)
    return np.rint(processed * 255.0).clip(0, 255).astype(np.uint8)


def extract_episode_id(path: Path) -> int:
    """Parse integer episode id from filenames like ``episode_00042.npz``."""
    stem = path.stem
    if "_" in stem:
        return int(stem.split("_")[-1])
    return int(stem)


def create_or_load_splits(
    rollouts_dir: Path,
    splits_path: Path,
    config: PreprocessConfig = DEFAULT_PREPROCESS_CONFIG,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create (or load existing) episode-level train/val split saved as JSON."""
    if splits_path.exists() and not overwrite:
        with open(splits_path, "r", encoding="utf-8") as f:
            return json.load(f)

    rollout_files = sorted(rollouts_dir.glob("*.npz"))
    episode_ids = [extract_episode_id(p) for p in rollout_files]
    expected = config.num_train_episodes + config.num_val_episodes
    if len(episode_ids) < expected:
        raise ValueError(
            f"Found {len(episode_ids)} episodes in {rollouts_dir}, need at least {expected}."
        )

    rng = np.random.default_rng(config.split_seed)
    perm = rng.permutation(episode_ids[:expected])
    train_ids = sorted(int(x) for x in perm[: config.num_train_episodes])
    val_ids = sorted(
        int(x)
        for x in perm[
            config.num_train_episodes : config.num_train_episodes + config.num_val_episodes
        ]
    )

    splits: dict[str, Any] = {
        "seed": config.split_seed,
        "num_train": len(train_ids),
        "num_val": len(val_ids),
        "preprocess_config": asdict(config),
        "train": train_ids,
        "val": val_ids,
    }

    ensure_dir(splits_path.parent)
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    return splits


def main(
    rollouts_dir: Optional[str] = None,
    splits_file: str = "data/splits.json",
) -> None:
    """Generate ``data/splits.json`` from the collected rollouts."""
    logger = setup_logger("preprocess")
    r_dir = resolve_path(rollouts_dir or "data/rollouts")
    s_path = resolve_path(splits_file)
    splits = create_or_load_splits(r_dir, s_path, overwrite=True)
    logger.info(
        "Saved episode splits to %s (train=%d, val=%d, seed=%d)",
        s_path,
        splits["num_train"],
        splits["num_val"],
        splits["seed"],
    )


if __name__ == "__main__":
    main()
