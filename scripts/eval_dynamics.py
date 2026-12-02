"""Model-agnostic dynamics evaluation, trivial baselines, and multi-seed aggregation."""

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
    compute_train_baselines,
    load_active_dims,
    load_split_episodes,
)
from src.eval_utils import evaluate_teacher_forced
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
    for i in range(num_windows):
        ep = eligible[i % len(eligible)]
        max_start = len(ep.mu) - total_len
        start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        windows.append((ep, start))
    return windows


def evaluate_trivial_baselines(
    windows: list[tuple[EpisodeLatents, int]],
    context_len: int,
    horizon: int,
    train_mean_mu: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute persistence (z_{t+h}=z_t) and predict-mean-latent MSE vs horizon."""
    total_len = context_len + horizon
    mu_batch = np.stack([ep.mu[s : s + total_len] for ep, s in windows], axis=0)
    targets = mu_batch[:, context_len:]  # (W, H, D)

    # Persistence: repeat last context frame mu[:, context_len - 1]
    last_ctx = mu_batch[:, context_len - 1 : context_len, :]
    persist_mse = np.mean((last_ctx - targets) ** 2, axis=-1)  # (W, H)

    # Mean latent predictor: repeat train-split per-dim mean mu
    mean_pred = train_mean_mu[np.newaxis, np.newaxis, :]
    mean_mse = np.mean((mean_pred - targets) ** 2, axis=-1)  # (W, H)

    def summarize(mse_mat: np.ndarray) -> dict[str, Any]:
        m = mse_mat.mean(axis=0)
        s = mse_mat.std(axis=0)
        return {
            "mse_mean": [float(x) for x in m],
            "mse_std": [float(x) for x in s],
            "mse_h1": float(m[0]),
            "mse_h10": float(m[min(9, horizon - 1)]),
            "mse_h25": float(m[min(24, horizon - 1)]),
            "mse_h50": float(m[min(49, horizon - 1)]),
            "mse_h200": float(m[-1]),
        }

    return {
        "persistence": summarize(persist_mse),
        "mean_latent": summarize(mean_mse),
    }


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

    mu_batch = torch.from_numpy(
        np.stack([ep.mu[s : s + total_len] for ep, s in windows], axis=0)
    ).to(device)
    a_batch = torch.from_numpy(
        np.stack([ep.actions[s : s + total_len] for ep, s in windows], axis=0)
    ).to(device)

    batch_size = mu_batch.shape[0]
    state = model.init_state(batch_size, device)

    with torch.no_grad():
        for t in range(context_len):
            out = model.step(mu_batch[:, t], a_batch[:, t], state, tau=tau)
            state = out.state_next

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
        "mse_h50": float(mean_curve[min(49, horizon - 1)]),
        "mse_h200": float(mean_curve[-1]),
        "mse_overall_mean": float(mean_curve.mean()),
    }


def evaluate_single_checkpoint(
    model_type: str,
    ckpt_path: Path,
    train_episodes: list[EpisodeLatents],
    val_episodes: list[EpisodeLatents],
    train_mean_mu: np.ndarray,
    train_mean_reward: float,
    seq_len: int,
    batch_size: int,
    context_len: int,
    num_rollouts: int,
    device: torch.device,
    eval_seed: int,
) -> dict[str, Any]:
    """Evaluate one checkpoint for one-step, event, H=50, and H=200 drift."""
    model, ckpt = load_dynamics_model(model_type, ckpt_path, device)
    done_pos_weight = float(ckpt.get("done_pos_weight", 1.0))

    val_ds = LatentSequenceDataset(
        val_episodes,
        seq_len=seq_len,
        seed=0,
        deterministic=True,
        val_stride=seq_len,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    one_step = evaluate_teacher_forced(
        model=model,
        val_loader=val_loader,
        done_pos_weight=done_pos_weight,
        device=device,
        constant_reward_pred=train_mean_reward,
        compute_full_event_metrics=True,
    )

    # H=50 evaluation (tau in {0.1, 0.5, 1.0} + trivial baselines)
    windows_50 = sample_rollout_windows(
        val_episodes=val_episodes,
        total_len=context_len + 50,
        num_windows=num_rollouts,
        seed=eval_seed,
    )
    baselines_50 = evaluate_trivial_baselines(
        windows_50, context_len=context_len, horizon=50, train_mean_mu=train_mean_mu
    )
    drift_50 = {
        f"tau_{tau}": evaluate_open_loop_drift(
            model, windows_50, context_len, 50, tau, device, eval_seed
        )
        for tau in (0.1, 0.5, 1.0)
    }

    # H=200 evaluation (tau in {0.5, 1.0} + trivial baselines)
    windows_200 = sample_rollout_windows(
        val_episodes=val_episodes,
        total_len=context_len + 200,
        num_windows=num_rollouts,
        seed=eval_seed + 100,
    )
    baselines_200 = evaluate_trivial_baselines(
        windows_200, context_len=context_len, horizon=200, train_mean_mu=train_mean_mu
    )
    drift_200 = {
        f"tau_{tau}": evaluate_open_loop_drift(
            model, windows_200, context_len, 200, tau, device, eval_seed
        )
        for tau in (0.5, 1.0)
    }

    return {
        "model_type": ckpt.get("model_type", model_type),
        "seed": int(ckpt.get("seed", eval_seed)),
        "checkpoint": str(ckpt_path),
        "best_epoch": int(ckpt.get("epoch", -1)),
        "z_dim": int(ckpt["z_dim"]),
        "num_parameters": int(model.count_parameters()),  # type: ignore[attr-defined]
        "one_step_and_events": one_step,
        "open_loop_h50": {
            **drift_50,
            **baselines_50,
        },
        "open_loop_h200": {
            **drift_200,
            **baselines_200,
        },
    }


def aggregate_seed_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean and std across per-seed evaluation reports."""
    def mean_std(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": float(arr.mean()), "std": float(arr.std())}

    scalar_keys = [
        "mdn_nll",
        "reward_mse",
        "constant_reward_mse",
        "reward_mse_ratio",
        "tile_bce",
        "done_bce",
        "tile_pr_auc",
        "tile_roc_auc",
        "tile_best_threshold",
        "tile_best_precision",
        "tile_best_recall",
        "tile_best_f1",
    ]
    one_step_agg = {
        k: mean_std([r["one_step_and_events"][k] for r in reports]) for k in scalar_keys
    }

    def agg_drift_block(block_key: str, method_keys: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for mkey in method_keys:
            curves = np.stack([r[block_key][mkey]["mse_mean"] for r in reports], axis=0)
            out[mkey] = {
                "mse_mean": [float(x) for x in curves.mean(axis=0)],
                "mse_std": [float(x) for x in curves.std(axis=0)],
                "mse_h1": mean_std([r[block_key][mkey]["mse_h1"] for r in reports]),
                "mse_h10": mean_std([r[block_key][mkey]["mse_h10"] for r in reports]),
                "mse_h25": mean_std([r[block_key][mkey]["mse_h25"] for r in reports]),
                "mse_h50": mean_std([r[block_key][mkey]["mse_h50"] for r in reports]),
                "mse_h200": mean_std([r[block_key][mkey]["mse_h200"] for r in reports]),
            }
        return out

    return {
        "model_type": reports[0]["model_type"],
        "seeds": [r["seed"] for r in reports],
        "best_epochs": [r["best_epoch"] for r in reports],
        "num_parameters": reports[0]["num_parameters"],
        "one_step_and_events": one_step_agg,
        "open_loop_h50": agg_drift_block(
            "open_loop_h50",
            ["tau_0.1", "tau_0.5", "tau_1.0", "persistence", "mean_latent"],
        ),
        "open_loop_h200": agg_drift_block(
            "open_loop_h200",
            ["tau_0.5", "tau_1.0", "persistence", "mean_latent"],
        ),
    }


def plot_drift_summary(summary: dict[str, Any], out_path: Path) -> None:
    """Plot H=50 and H=200 open-loop drift curves (mean ± std) with trivial baselines."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    styles_50 = [
        ("tau_0.1", "LSTM-MDN tau=0.1", "#1f77b4", "-"),
        ("tau_0.5", "LSTM-MDN tau=0.5", "#2ca02c", "-"),
        ("tau_1.0", "LSTM-MDN tau=1.0", "#d62728", "-"),
        ("persistence", "Persistence (z_t)", "#7f7f7f", "--"),
        ("mean_latent", "Mean Latent", "#111111", ":"),
    ]
    h50 = np.arange(1, 51)
    for key, label, color, ls in styles_50:
        blk = summary["open_loop_h50"][key]
        m = np.asarray(blk["mse_mean"], dtype=np.float64)
        s = np.asarray(blk["mse_std"], dtype=np.float64)
        ax1.plot(h50, m, label=label, color=color, linestyle=ls, linewidth=2.0)
        if np.any(s > 0):
            ax1.fill_between(h50, np.maximum(m - s, 0.0), m + s, color=color, alpha=0.16)

    ax1.set_title("Open-Loop Drift (K=10 context, H=50)")
    ax1.set_xlabel("Horizon h (steps)")
    ax1.set_ylabel("Latent MSE (mean ± std across seeds)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    styles_200 = [
        ("tau_0.5", "LSTM-MDN tau=0.5", "#2ca02c", "-"),
        ("tau_1.0", "LSTM-MDN tau=1.0", "#d62728", "-"),
        ("persistence", "Persistence (z_t)", "#7f7f7f", "--"),
        ("mean_latent", "Mean Latent", "#111111", ":"),
    ]
    h200 = np.arange(1, 201)
    for key, label, color, ls in styles_200:
        blk = summary["open_loop_h200"][key]
        m = np.asarray(blk["mse_mean"], dtype=np.float64)
        s = np.asarray(blk["mse_std"], dtype=np.float64)
        ax2.plot(h200, m, label=label, color=color, linestyle=ls, linewidth=2.0)
        if np.any(s > 0):
            ax2.fill_between(h200, np.maximum(m - s, 0.0), m + s, color=color, alpha=0.16)

    ax2.set_title("Long-Horizon Open-Loop Drift (K=10 context, H=200)")
    ax2.set_xlabel("Horizon h (steps)")
    ax2.set_ylabel("Latent MSE (mean ± std across seeds)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for per-seed and aggregated dynamics evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate dynamics models across seeds.")
    parser.add_argument("--model-type", type=str, default="lstm_mdn")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=[
            "checkpoints/mdn_rnn/seed42/mdn_rnn_best.pt",
            "checkpoints/mdn_rnn/seed43/mdn_rnn_best.pt",
            "checkpoints/mdn_rnn/seed44/mdn_rnn_best.pt",
        ],
        help="One or more checkpoint paths to evaluate and aggregate.",
    )
    parser.add_argument("--latents-dir", type=str, default="data/latents")
    parser.add_argument("--splits-file", type=str, default="data/splits.json")
    parser.add_argument("--active-dims-file", type=str, default="data/active_dims.json")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--context-len", type=int, default=10)
    parser.add_argument("--num-rollouts", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--prefix", type=str, default="baseline_lstm")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--eval-seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """Evaluate all checkpoints, write per-seed JSONs, summary JSON, and drift plot."""
    args = parse_args()
    logger = setup_logger("eval_dynamics")
    set_seed(args.eval_seed)

    device = resolve_device(args.device)
    out_dir = ensure_dir(resolve_path(args.out_dir))
    active_dims = load_active_dims(resolve_path(args.active_dims_file))

    with open(resolve_path(args.splits_file), "r", encoding="utf-8") as f:
        splits = json.load(f)
    train_ids = [int(x) for x in splits["train"]]
    val_ids = [int(x) for x in splits["val"]]

    train_episodes = load_split_episodes(resolve_path(args.latents_dir), train_ids, active_dims)
    val_episodes = load_split_episodes(resolve_path(args.latents_dir), val_ids, active_dims)
    train_mean_mu, train_mean_reward = compute_train_baselines(train_episodes)

    reports: list[dict[str, Any]] = []
    for ckpt_str in args.checkpoints:
        ckpt_path = resolve_path(ckpt_str)
        report = evaluate_single_checkpoint(
            model_type=args.model_type,
            ckpt_path=ckpt_path,
            train_episodes=train_episodes,
            val_episodes=val_episodes,
            train_mean_mu=train_mean_mu,
            train_mean_reward=train_mean_reward,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            context_len=args.context_len,
            num_rollouts=args.num_rollouts,
            device=device,
            eval_seed=args.eval_seed,
        )
        reports.append(report)

        seed_id = report["seed"]
        seed_json = out_dir / f"{args.prefix}_seed{seed_id}.json"
        with open(seed_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        os_m = report["one_step_and_events"]
        logger.info(
            "Seed %d (ep %d): val_NLL=%.4f | rew_MSE=%.4f (const=%.4f, ratio=%.3f) | "
            "tile PR-AUC=%.4f ROC-AUC=%.4f F1=%.4f@%.3f",
            seed_id,
            report["best_epoch"],
            os_m["mdn_nll"],
            os_m["reward_mse"],
            os_m["constant_reward_mse"],
            os_m["reward_mse_ratio"],
            os_m["tile_pr_auc"],
            os_m["tile_roc_auc"],
            os_m["tile_best_f1"],
            os_m["tile_best_threshold"],
        )

    summary = aggregate_seed_reports(reports)
    summary_path = out_dir / f"{args.prefix}_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_path = out_dir / f"{args.prefix}_drift.png"
    plot_drift_summary(summary, plot_path)

    os_agg = summary["one_step_and_events"]
    logger.info(
        "=== Summary (%d seeds) === val_NLL=%.4f±%.4f | rew_MSE=%.4f±%.4f (ratio=%.3f±%.3f) | "
        "tile PR-AUC=%.4f±%.4f",
        len(reports),
        os_agg["mdn_nll"]["mean"],
        os_agg["mdn_nll"]["std"],
        os_agg["reward_mse"]["mean"],
        os_agg["reward_mse"]["std"],
        os_agg["reward_mse_ratio"]["mean"],
        os_agg["reward_mse_ratio"]["std"],
        os_agg["tile_pr_auc"]["mean"],
        os_agg["tile_pr_auc"]["std"],
    )
    logger.info("Saved summary -> %s and plot -> %s", summary_path, plot_path)


if __name__ == "__main__":
    main()
