"""Road-gray pixel detection and on-road heuristics for 96x96 CarRacing frames."""

from __future__ import annotations

import numpy as np

# Car sits around rows 64..77, cols 45..50 in 96x96 frames (above the 12-row HUD at 84..95)
CAR_PATCH_ROWS = slice(62, 80)
CAR_PATCH_COLS = slice(40, 56)
ON_ROAD_GRAY_THRESHOLD = 0.25


def road_gray_mask(frames: np.ndarray) -> np.ndarray:
    """Return boolean mask of gray asphalt road pixels for ``(..., H, W, 3)`` uint8."""
    r = frames[..., 0].astype(np.int16)
    g = frames[..., 1].astype(np.int16)
    b = frames[..., 2].astype(np.int16)
    max_diff = np.maximum(np.maximum(np.abs(r - g), np.abs(g - b)), np.abs(r - b))
    return (max_diff <= 15) & (r >= 80) & (r <= 140)


def compute_on_road_mask(
    obs: np.ndarray, threshold: float = ON_ROAD_GRAY_THRESHOLD
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-step ``(on_road_bool, road_gray_frac)`` for ``(T, 96, 96, 3)`` obs."""
    patch = obs[:, CAR_PATCH_ROWS, CAR_PATCH_COLS, :]
    gray_frac = road_gray_mask(patch).mean(axis=(1, 2)).astype(np.float32)
    return (gray_frac >= threshold), gray_frac
