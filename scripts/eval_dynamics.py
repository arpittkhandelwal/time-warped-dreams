"""Model-agnostic dynamics evaluation: one-step NLL, open-loop drift, and tile-event AUC."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.latent_seq import (
    EpisodeLatents,
    LatentSequenceDataset,
    load_active_dims,
    load_split_episodes,
)
from src.models.base import DynamicsModel
from src.models.mdn_rnn import MDNRNN
from src.models.vae import resolve_device
from src.utils import ensure_dir, resolve_path, set_seed, setup_logger


def load_dynamics_model(
    model_type: str, ckpt_path: Path, device: torch.device
) -> tuple[DynamicsModel, dict[str, Any]]:
    """Model registry loader so future Neural CDE models plug into the same evaluator."""
    ckpt = torch.load(ckpt_path, map_location=device)
    resolved_type = ckpt.get("model_type", model_type)

    if resolved_type == "lstm_mdn":
        model = MDNRNN(
            z_dim=int(ckpt["z_dim"]),
            action_dim=int(ckpt.get("action_dim", 3)),
            hidden_size=int(ckpt.get("hidden_size", 256)),
            num_gaussians=int(ckpt.get("num_gaussians", 5)),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return model, ckpt

    raise ValueError(f"Unsupported model_type: {resolved_type}")


def compute_roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact ROC-AUC via rank averaging (no external dependencies)."""
    y = np.asarray(labels, dtype=bool)
    pos_count = int(np.sum(y))
    neg_count = int(len(y) - pos_count)
    if pos_count == 0 or neg_count == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty_like(sorted_scores, dtype=np.float64)

    # Average ranks for ties
    n = len(sorted_scores)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_rank
        i = j

    pos_ranks_sum = float(np.sum(ranks[y[order]]))
    auc = (pos_ranks_sum - pos_count * (pos_count + 1) / 2.0) / (pos_count * neg_count)
    return float(auc)


def evaluate_one_step_and_events(
    model: DynamicsModel,
    val_episodes: list[EpisodeLatents],
    seq_len: int,
    batch_size: int,
    done_pos_weight: float,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate one-step NLL, auxiliary losses, and tile_event P/R/F1/AUC."""
    val_ds = LatentSequenceDataset(
        val_episodes,
        seq_len=seq_len,
        seed=0,
        deterministic=True,
        val_stride=seq_len,
    )
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    total_steps = 0
    mdn_sum = 0.0
    rew_sum = 0.0
    tile_bce_sum = 0.0
    done_bce_sum = 0.0
    all_tile_probs: list[np.ndarray] = []
    all_tile_targets: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            z_in = batch["z_in"].to(device)
            a_in = batch["a_in"].to(device)
            z_target = batch["z_target"].to(device)
            tile_target = batch["tile_target"].to(device)
            reward_target = batch["reward_target"].to(device)
            done_target = batch["done_target"].to(device)

            out = model.evaluate_sequence(
                z_seq=z_in,
                action_seq=a_in,
                z_target=z_target,
                tile_target=tile_target,
                reward_target=reward_target,
                done_target=done_target,
                done_pos_weight=done_pos_weight,
            )

            n = z_in.shape[0] * z_in.shape[1]
            total_steps += n
            mdn_sum += float(out["mdn_nll"].item()) * n
            rew_sum += float(out["reward_mse"].item()) * n
            tile_bce_sum += float(out["tile_bce"].item()) * n
            done_bce_sum += float(out["done_bce"].item()) * n

            all_tile_probs.append(out["tile_prob"].cpu().numpy().ravel())
            all_tile_targets.append(tile_target.cpu().numpy().ravel())

    probs = np.concatenate(all_tile_probs)
    targets = np.concatenate(all_tile_targets) > 0.5
    preds = probs >= 0.5

    tp = int(np.sum(preds & targets))
    fp = int(np.sum(preds & ~targets))
    fn = int(np.sum(~preds & targets))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    auc = compute_roc_auc(targets, probs)

    return {
        "val_steps": float(total_steps),
        "val_mdn_nll": mdn_sum / total_steps,
        "val_reward_mse": rew_sum / total_steps,
        "val_tile_bce": tile_bce_sum / total_steps,
        "val_done_bce": done_bce_sum / total_steps,
        "tile_pos_rate": float(np.mean(targets)),
        "tile_precision": float(precision),
        "tile_recall": float(recall),
        "tile_f1": float(f1),
        "tile_roc_auc": float(auc),
    }


def sample_rollout_windows(
    val_episodes: list[EpisodeLatents],
    total_len: int,
    num_windows: int,
    seed: int,
) -> list[tuple[EpisodeLatents, int]]:
    """Select ``num_windows`` validation slices of length ``total_len``."""
    rng = np.random.default_rng(seed)
    eligible = [ep for ep in val_episodes if len(ep.mu) >= total_len]
    if not eligible:
        raise ValueError(f"No validation episodes have length >= {total_len}.")

    windows: list[tuple[EpisodeLatents, int]] = []
    # Spread evenly across val episodes first, then sample additional starts if needed
    for i in range(num_windows):
        ep = eligible[i % len(eligible)]
        max_start = len(ep.mu) - total_len
        start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        windows.append((ep, start))
    return windows


def evaluate_open_loop_drift(
    model: DynamicsModel,
    windows: list[tuple[EpisodeLatents, int]],
    context_len: int,
    horizon: int,
    tau: float,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Feed K real context steps, then roll out H steps open-loop with model's own z."""
    set_seed(seed)
    total_len = context_len + horizon

    # Batch all windows together for fast open-loop rollout on device
    mu_batch = torch.from_numpy(
        np.stack([ep.mu[s : s + total_len] for ep, s in windows], axis=0)
    ).to(device)
    a_batch = torch.from_numpy(
        np.stack([ep.actions[s : s + total_len] for ep, s in windows], axis=0)
    ).to(device)

    batch_size = mu_batch.shape[0]
    state = model.init_state(batch_size, device)

    with torch.no_grad():
        # Warm up hidden state using K real context steps (z_t = real mu_t)
        for t in range(context_len):
            out = model.step(mu_batch[:, t], a_batch[:, t], state, tau=tau)
            state = out.state_next

        # At the end of context (step context_len - 1), out.z_next predicts step context_len
        z_curr = out.z_next
        horizon_mse: list[np.ndarray] = []

        for h in range(horizon):
            t_gt = context_len + h
            per_win_mse = torch.mean((z_curr - mu_batch[:, t_gt]) ** 2, dim=-1)
            horizon_mse.append(per_win_mse.cpu().numpy())

            if h < horizon - 1:
                out = model.step(z_curr, a_batch[:, t_gt], state, tau=tau)
                state = out.state_next
                z_curr = out.z_next

    # Shape: (num_windows, horizon)
    mse_matrix = np.stack(horizon_mse, axis=1)
    mean_curve = mse_matrix.mean(axis=0)
    std_curve = mse_matrix.std(axis=0)

    return {
        "tau": float(tau),
        "num_windows": int(batch_size),
        "context_len": int(context_len),
        "horizon": int(horizon),
        "mse_mean": [float(x) for x in mean_curve],
        "mse_std": [float(x) for x in std_curve],
        "mse_h1": float(mean_curve[0]),
        "mse_h10": float(mean_curve[min(9, horizon - 1)]),
        "mse_h25": float(mean_curve[min(24, horizon - 1)]),
        "mse_h50": float(mean_curve[-1]),
        "mse_overall_mean": float(mean_curve.mean()),
    }


def plot_open_loop_drift(
    drift_results: list[dict[str, Any]], out_path: Path
) -> None:
    """Plot open-loop latent MSE vs horizon with ±1 std bands."""
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    colors = ["#1f77b4", "#d62728", "#2ca02c"]

    for res, color in zip(drift_results, colors):
        horizons = np.arange(1, res["horizon"] + 1)
        mean = np.asarray(res["mse_mean"], dtype=np.float64)
        std = np.asarray(res["mse_std"], dtype=np.float64)
        ax.plot(horizons, mean, label=f"tau={res['tau']:.1f}", color=color, linewidth=2.0)
        ax.fill_between(
            horizons,
            np.maximum(mean - std, 0.0),
            mean + std,
            color=color,
            alpha=0.18,
        )

    ax.set_xlabel("Open-loop Horizon h (steps)")
    ax.set_ylabel("Latent MSE (mean ± 1 std over windows)")
    ax.set_title("Open-Loop Rollout Drift (K=10 context, H=50 predicted)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dynamics evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate world-model dynamics on val split.")
    parser.add_argument("--model-type", type=str, default="lstm_mdn", help="Model registry key.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/mdn_rnn/mdn_rnn_best.pt",
        help="Path to dynamics checkpoint.",
    )
    parser.add_argument("--latents-dir", type=str, default="data/latents")
    parser.add_argument("--splits-file", type=str, default="data/splits.json")
    parser.add_argument("--active-dims-file", type=str, default="data/active_dims.json")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--context-len", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--num-rollouts", type=int, default=100)
    parser.add_argument("--out-json", type=str, default="results/baseline_lstm.json")
    parser.add_argument("--out-plot", type=str, default="results/open_loop_drift.png")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """Run one-step, event, and open-loop drift evaluation and save JSON + plot."""
    args = parse_args()
    logger = setup_logger("eval_dynamics")
    set_seed(args.seed)

    device = resolve_device(args.device)
    ckpt_path = resolve_path(args.checkpoint)
    model, ckpt = load_dynamics_model(args.model_type, ckpt_path, device)

    active_dims = ckpt.get("active_dims") or load_active_dims(resolve_path(args.active_dims_file))
    with open(resolve_path(args.splits_file), "r", encoding="utf-8") as f:
        val_ids = [int(x) for x in json.load(f)["val"]]

    val_episodes = load_split_episodes(resolve_path(args.latents_dir), val_ids, active_dims)
    done_pos_weight = float(ckpt.get("done_pos_weight", 1.0))

    one_step = evaluate_one_step_and_events(
        model=model,
        val_episodes=val_episodes,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        done_pos_weight=done_pos_weight,
        device=device,
    )

    windows = sample_rollout_windows(
        val_episodes=val_episodes,
        total_len=args.context_len + args.horizon,
        num_windows=args.num_rollouts,
        seed=args.seed,
    )

    drift_tau1 = evaluate_open_loop_drift(
        model=model,
        windows=windows,
        context_len=args.context_len,
        horizon=args.horizon,
        tau=1.0,
        device=device,
        seed=args.seed,
    )
    drift_tau05 = evaluate_open_loop_drift(
        model=model,
        windows=windows,
        context_len=args.context_len,
        horizon=args.horizon,
        tau=0.5,
        device=device,
        seed=args.seed,
    )

    out_plot = resolve_path(args.out_plot)
    plot_open_loop_drift([drift_tau1, drift_tau05], out_plot)

    report = {
        "model_type": ckpt.get("model_type", args.model_type),
        "checkpoint": str(ckpt_path),
        "epoch": int(ckpt.get("epoch", -1)),
        "z_dim": len(active_dims),
        "one_step_and_events": one_step,
        "open_loop_drift": {
            "tau_1.0": drift_tau1,
            "tau_0.5": drift_tau05,
        },
    }

    out_json = resolve_path(args.out_json)
    ensure_dir(out_json.parent)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "One-step val_mdn_nll=%.4f | reward_mse=%.4f | tile P=%.3f R=%.3f F1=%.3f AUC=%.4f",
        one_step["val_mdn_nll"],
        one_step["val_reward_mse"],
        one_step["tile_precision"],
        one_step["tile_recall"],
        one_step["tile_f1"],
        one_step["tile_roc_auc"],
    )
    logger.info(
        "Open-loop drift (tau=1.0): h1=%.4f h10=%.4f h25=%.4f h50=%.4f (mean=%.4f)",
        drift_tau1["mse_h1"],
        drift_tau1["mse_h10"],
        drift_tau1["mse_h25"],
        drift_tau1["mse_h50"],
        drift_tau1["mse_overall_mean"],
    )
    logger.info(
        "Open-loop drift (tau=0.5): h1=%.4f h10=%.4f h25=%.4f h50=%.4f (mean=%.4f)",
        drift_tau05["mse_h1"],
        drift_tau05["mse_h10"],
        drift_tau05["mse_h25"],
        drift_tau05["mse_h50"],
        drift_tau05["mse_overall_mean"],
    )
    logger.info("Saved metrics -> %s and drift plot -> %s", out_json, out_plot)


if __name__ == "__main__":
    main()
