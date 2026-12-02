"""Fit and evaluate an isotonic tile-event calibrator on split halves of val episodes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_dynamics import load_dynamics_model
from src.calibration import IsotonicCalibrator
from src.data.latent_seq import (
    EpisodeLatents,
    LatentSequenceDataset,
    load_active_dims,
    load_split_episodes,
    load_v1_v2_splits,
)
from src.eval_utils import compute_reliability_bins
from src.models.vae import resolve_device
from src.utils import ensure_dir, resolve_path, setup_logger


def collect_tile_predictions(
    model: torch.nn.Module,
    episodes: list[EpisodeLatents],
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect teacher-forced ``tile_prob`` and binary ground-truth ``tile_event``."""
    ds = LatentSequenceDataset(
        episodes, seq_len=seq_len, seed=0, deterministic=True, val_stride=seq_len
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    probs: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            out = model.evaluate_sequence(  # type: ignore[attr-defined]
                z_seq=batch["z_in"].to(device),
                action_seq=batch["a_in"].to(device),
                z_target=batch["z_target"].to(device),
                tile_target=batch["tile_target"].to(device),
                reward_target=batch["reward_target"].to(device),
                done_target=batch["done_target"].to(device),
                done_pos_weight=1.0,
            )
            probs.append(out["tile_prob"].cpu().numpy().ravel())
            targets.append(batch["tile_target"].cpu().numpy().ravel())

    return np.concatenate(probs), (np.concatenate(targets) > 0.5)


def main() -> None:
    """Fit isotonic calibrator on half of val episodes, evaluate on other half, save JSON."""
    parser = argparse.ArgumentParser(description="Fit & evaluate tile-head isotonic calibrator.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/mdn_rnn_v2/seed42/mdn_rnn_best.pt")
    parser.add_argument("--splits-file", type=str, default="data/splits_v2.json")
    parser.add_argument("--val-key", type=str, default="val_r2", help="Split key to split 50/50 for calibration.")
    parser.add_argument("--latents-dir", type=str, default="data/latents")
    parser.add_argument("--latents-r2-dir", type=str, default="data/latents_r2")
    parser.add_argument("--out", type=str, default="checkpoints/mdn_rnn_v2/tile_calibrator_r2.json")
    parser.add_argument("--report-out", type=str, default="results/tile_calibration_v2.json")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    logger = setup_logger("calibrate_tile_head")
    device = resolve_device(args.device)

    ckpt_path = resolve_path(args.checkpoint)
    model, _ = load_dynamics_model("lstm_mdn", ckpt_path, device)
    active_dims = load_active_dims(resolve_path("data/active_dims.json"))

    loaded = load_v1_v2_splits(
        splits_path=resolve_path(args.splits_file),
        latents_v1_dir=resolve_path(args.latents_dir),
        latents_r2_dir=resolve_path(args.latents_r2_dir),
        active_dims=active_dims,
    )
    train_eps = loaded["train"]
    bonuses = [
        ep.rewards[ep.tile_event > 0.5] + 0.1
        for ep in train_eps
        if np.any(ep.tile_event > 0.5)
    ]
    mean_tile_bonus = float(np.concatenate(bonuses).mean())

    cal_episodes = loaded[args.val_key] if args.val_key in loaded else loaded["val_all"]
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(cal_episodes))
    half = len(cal_episodes) // 2
    fit_eps = [cal_episodes[i] for i in perm[:half]]
    eval_eps = [cal_episodes[i] for i in perm[half:]]

    p_fit, y_fit = collect_tile_predictions(model, fit_eps, 64, 64, device)
    p_eval, y_eval = collect_tile_predictions(model, eval_eps, 64, 64, device)

    calibrator = IsotonicCalibrator().fit(p_fit, y_fit)
    p_eval_cal = calibrator.predict(p_eval)

    brier_before = float(np.mean((p_eval - y_eval.astype(np.float64)) ** 2))
    brier_after = float(np.mean((p_eval_cal - y_eval.astype(np.float64)) ** 2))

    bins_before, ece_before = compute_reliability_bins(y_eval, p_eval, num_bins=10)
    bins_after, ece_after = compute_reliability_bins(y_eval, p_eval_cal, num_bins=10)

    out_path = resolve_path(args.out)
    payload = calibrator.to_dict()
    payload["mean_tile_bonus"] = mean_tile_bonus
    payload["fit_episodes"] = len(fit_eps)
    payload["eval_episodes"] = len(eval_eps)
    payload["val_key"] = args.val_key
    ensure_dir(out_path.parent)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    report = {
        "method": "isotonic_pav",
        "val_key": args.val_key,
        "checkpoint": str(args.checkpoint),
        "mean_tile_bonus": mean_tile_bonus,
        "eval_actual_rate": float(np.mean(y_eval)),
        "before": {
            "brier": brier_before,
            "ece": ece_before,
            "mean_pred_prob": float(np.mean(p_eval)),
            "bins": bins_before,
        },
        "after": {
            "brier": brier_after,
            "ece": ece_after,
            "mean_pred_prob": float(np.mean(p_eval_cal)),
            "bins": bins_after,
        },
    }
    report_path = resolve_path(args.report_out)
    ensure_dir(report_path.parent)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("mean_tile_bonus (train)=%.4f | saved calibrator -> %s", mean_tile_bonus, out_path)
    logger.info(
        "Held-out %d %s eps: Brier %.6f -> %.6f | ECE %.5f -> %.5f | mean_p %.5f -> %.5f (actual %.5f)",
        len(eval_eps),
        args.val_key,
        brier_before,
        brier_after,
        ece_before,
        ece_after,
        float(np.mean(p_eval)),
        float(np.mean(p_eval_cal)),
        float(np.mean(y_eval)),
    )


if __name__ == "__main__":
    main()
