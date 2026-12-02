"""Build stratified splits_v2.json combining v1 (900/100) and Round-2 (450/50)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import ensure_dir, resolve_path, setup_logger


def main() -> None:
    """Create data/splits_v2.json with stratified Round-2 train/val splits."""
    logger = setup_logger("build_splits_v2")
    seed = 42
    rng = np.random.default_rng(seed)

    with open(resolve_path("data/splits.json"), "r", encoding="utf-8") as f:
        v1 = json.load(f)

    with open(resolve_path("data/rollouts_r2/manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)

    by_mode: dict[str, list[int]] = {}
    for fname, mode in sorted(manifest["episodes"].items()):
        ep_id = int(Path(fname).stem.split("_")[-1])
        by_mode.setdefault(mode, []).append(ep_id)

    total_r2 = sum(len(v) for v in by_mode.values())
    if total_r2 != 500:
        raise ValueError(f"Expected 500 Round-2 episodes, found {total_r2}")

    # Proportional stratified 10% val allocation summing to exactly 50
    val_counts = {m: int(round(len(ids) * 0.10)) for m, ids in by_mode.items()}
    diff = 50 - sum(val_counts.values())
    if diff != 0:
        largest_mode = max(by_mode.keys(), key=lambda m: len(by_mode[m]))
        val_counts[largest_mode] += diff

    train_r2: list[int] = []
    val_r2: list[int] = []
    val_r2_modes: dict[str, int] = {}
    train_r2_modes: dict[str, int] = {}

    for mode, ids in sorted(by_mode.items()):
        perm = rng.permutation(ids)
        n_val = val_counts[mode]
        v_ids = sorted(int(x) for x in perm[:n_val])
        t_ids = sorted(int(x) for x in perm[n_val:])
        val_r2.extend(v_ids)
        train_r2.extend(t_ids)
        val_r2_modes[mode] = len(v_ids)
        train_r2_modes[mode] = len(t_ids)

    train_r2.sort()
    val_r2.sort()

    payload = {
        "seed": seed,
        "train_v1": [int(x) for x in v1["train"]],
        "val_v1": [int(x) for x in v1["val"]],
        "train_r2": train_r2,
        "val_r2": val_r2,
        "r2_train_mode_counts": train_r2_modes,
        "r2_val_mode_counts": val_r2_modes,
    }
    out_path = resolve_path("data/splits_v2.json")
    ensure_dir(out_path.parent)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    logger.info(
        "Saved %s | v1=(%d/%d) | r2=(%d/%d) | r2 val modes=%s",
        out_path,
        len(payload["train_v1"]),
        len(payload["val_v1"]),
        len(train_r2),
        len(val_r2),
        val_r2_modes,
    )


if __name__ == "__main__":
    main()
