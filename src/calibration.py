"""Pure-NumPy Isotonic Regression (PAV) calibrator for binary event probabilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class IsotonicCalibrator:
    """Monotonic non-parametric probability calibrator fitted via Pool Adjacent Violators."""

    def __init__(
        self,
        x_points: np.ndarray | None = None,
        y_points: np.ndarray | None = None,
    ) -> None:
        self.x_points = x_points
        self.y_points = y_points

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> "IsotonicCalibrator":
        """Fit isotonic step function mapping predicted probs -> calibrated probabilities."""
        x = np.asarray(probs, dtype=np.float64).ravel()
        y = np.asarray(labels, dtype=np.float64).ravel()
        if len(x) == 0:
            raise ValueError("Cannot fit IsotonicCalibrator on empty arrays.")

        order = np.argsort(x, kind="mergesort")
        x_sorted = x[order]
        y_sorted = y[order]

        # Collapse duplicate x values into weighted blocks
        uniq_x, idx_start, counts = np.unique(
            x_sorted, return_index=True, return_counts=True
        )
        block_sums = np.add.reduceat(y_sorted, idx_start)

        # Pool Adjacent Violators (PAV) stack of [sum_y, count, x_min, x_max]
        blocks: list[list[float]] = []
        for xv, sy, cnt in zip(uniq_x, block_sums, counts):
            blocks.append([float(sy), float(cnt), float(xv), float(xv)])
            while len(blocks) >= 2:
                prev_mean = blocks[-2][0] / blocks[-2][1]
                curr_mean = blocks[-1][0] / blocks[-1][1]
                if prev_mean <= curr_mean:
                    break
                last = blocks.pop()
                blocks[-1][0] += last[0]
                blocks[-1][1] += last[1]
                blocks[-1][3] = last[3]

        # Store block endpoints for clean piecewise-linear interpolation via np.interp
        xs: list[float] = []
        ys: list[float] = []
        for sy, cnt, x_lo, x_hi in blocks:
            val = float(np.clip(sy / cnt, 0.0, 1.0))
            xs.append(x_lo)
            ys.append(val)
            if x_hi > x_lo:
                xs.append(x_hi)
                ys.append(val)

        self.x_points = np.asarray(xs, dtype=np.float64)
        self.y_points = np.asarray(ys, dtype=np.float64)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        """Transform array of predicted probabilities to calibrated probabilities."""
        if self.x_points is None or self.y_points is None:
            raise RuntimeError("IsotonicCalibrator must be fitted or loaded first.")
        p = np.asarray(probs, dtype=np.float64)
        cal = np.interp(p, self.x_points, self.y_points)
        return np.clip(cal, 0.0, 1.0).astype(probs.dtype if isinstance(probs, np.ndarray) else np.float32)

    def predict_scalar(self, prob: float) -> float:
        """Calibrate a single scalar probability."""
        if self.x_points is None or self.y_points is None:
            raise RuntimeError("IsotonicCalibrator must be fitted or loaded first.")
        return float(np.clip(np.interp(float(prob), self.x_points, self.y_points), 0.0, 1.0))

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibrator to a JSON-compatible dict."""
        if self.x_points is None or self.y_points is None:
            raise RuntimeError("Cannot serialize unfitted calibrator.")
        return {
            "method": "isotonic_pav",
            "x_points": [float(v) for v in self.x_points],
            "y_points": [float(v) for v in self.y_points],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "IsotonicCalibrator":
        """Deserialize calibrator from dict."""
        return cls(
            x_points=np.asarray(payload["x_points"], dtype=np.float64),
            y_points=np.asarray(payload["y_points"], dtype=np.float64),
        )

    def save(self, path: Path) -> None:
        """Save calibrator JSON to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "IsotonicCalibrator":
        """Load calibrator JSON from disk."""
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
