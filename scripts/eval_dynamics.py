"""Model-agnostic dynamics evaluation: NLL references, fair 16-sample drift, and calibration."""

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
    compute_train_gaussian_stats,
    load_active_dims,
    load_split_episodes,
)
from src.eval_utils import evaluate_teacher_forced, score_ensemble_rollouts
from src.models.base import DynamicsModel
from src.models.mdn_rnn import MDNRNN
from src.models.vae import resolve_device
from src.utils import ensure_dir, resolve_path, set_seed, setup_logger

REPORT_HORIZONS = (1, 5, 10, 25, 50, 100, 200)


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


def summarize_curve_dict(curves: dict[str, np.ndarray]) -> dict[str, Any]:
    """Summarize ``(W, H)`` metric matrices into mean curves and target horizon values."""
    out: dict[str, Any] = {}
    for name, mat in curves.items():
        mean_c = mat.mean(axis=0)
        std_c = mat.std(axis=0)
        out[name] = {
            "curve_mean": [float(x) for x in mean_c],
            "curve_std": [float(x) for x in std_c],
            "horizons": {str(h): float(mean_c[h - 1]) for h in REPORT_HORIZONS if h <= len(mean_c)},
        }
    return out


def evaluate_stochastic_baselines(
    windows: list[tuple[EpisodeLatents, int]],
    context_len: int,
    horizon: int,
    num_samples: int,
    train_stats: dict[str, np.ndarray],
    seed: int,
) -> dict[str, Any]:
    """Evaluate deterministic and 16-sample stochastic persistence & marginal baselines."""
    rng = np.random.default_rng(seed)
    total_len = context_len + horizon
    mu_batch = np.stack([ep.mu[s : s + total_len] for ep, s in windows], axis=0)
    targets = mu_batch[:, context_len:]  # (W, H, D)
    w, h, d = targets.shape

    last_ctx = mu_batch[:, context_len - 1 : context_len, :]  # (W, 1, D)
    det_persist_mse = np.mean((last_ctx - targets) ** 2, axis=-1)

    mean_mu = train_stats["mean_mu"]
    std_mu = train_stats["std_mu"]
    std_mu_res = train_stats["std_mu_res"]

    det_mean_mse = np.mean((mean_mu[np.newaxis, np.newaxis, :] - targets) ** 2, axis=-1)

    # 16-sample Persistence + Gaussian-residual random walk
    eps_rw = rng.standard_normal((w, num_samples, h, d)).astype(np.float32)
    steps_rw = eps_rw * std_mu_res[np.newaxis, np.newaxis, np.newaxis, :]
    rw_samples = last_ctx[:, np.newaxis, :, :] + np.cumsum(steps_rw, axis=2)
    rw_scores = score_ensemble_rollouts(rw_samples, targets)

    # 16-sample Data-marginal Gaussian
    eps_mg = rng.standard_normal((w, num_samples, h, d)).astype(np.float32)
    mg_samples = (
        mean_mu[np.newaxis, np.newaxis, np.newaxis, :]
        + eps_mg * std_mu[np.newaxis, np.newaxis, np.newaxis, :]
    )
    mg_scores = score_ensemble_rollouts(mg_samples, targets)

    return {
        "persistence_det": summarize_curve_dict({"single_mse": det_persist_mse}),
        "mean_latent_det": summarize_curve_dict({"single_mse": det_mean_mse}),
        "persistence_gaussian": summarize_curve_dict(rw_scores),
        "marginal_gaussian": summarize_curve_dict(mg_scores),
    }


def evaluate_model_rollouts(
    model: DynamicsModel,
    windows: list[tuple[EpisodeLatents, int]],
    context_len: int,
    horizon: int,
    num_samples: int,
    tau: float,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Run ``num_samples`` independent open-loop rollouts per window for drift & reward cal."""
    set_seed(seed)
    total_len = context_len + horizon

    mu_batch = torch.from_numpy(
        np.stack([ep.mu[s : s + total_len] for ep, s in windows], axis=0)
    ).to(device)
    a_batch = torch.from_numpy(
        np.stack([ep.actions[s : s + total_len] for ep, s in windows], axis=0)
    ).to(device)
    targets_np = mu_batch[:, context_len:].cpu().numpy()  # (W, H, D)

    w_count = mu_batch.shape[0]
    d_dim = mu_batch.shape[2]

    # Warm up hidden state deterministically over K=10 real context frames
    ctx_state = model.init_state(w_count, device)
    with torch.no_grad():
        for t in range(context_len - 1):
            out = model.step(mu_batch[:, t], a_batch[:, t], ctx_state, tau=tau)
            ctx_state = out.state_next
        # Tile context state and last context latent across M samples in parallel
        last_ctx_z = mu_batch[:, context_len - 1].unsqueeze(1).expand(w_count, num_samples, d_dim).reshape(
            w_count * num_samples, d_dim
        )
        last_ctx_a = a_batch[:, context_len - 1].unsqueeze(1).expand(w_count, num_samples, 3).reshape(
            w_count * num_samples, 3
        )
        if isinstance(ctx_state, tuple):
            state = tuple(
                s.unsqueeze(2).expand(1, w_count, num_samples, -1).reshape(1, w_count * num_samples, -1).contiguous()
                for s in ctx_state
            )
        else:
            state = ctx_state.unsqueeze(1).expand(w_count, num_samples, -1).reshape(
                w_count * num_samples, -1
            ).contiguous()

        out = model.step(last_ctx_z, last_ctx_a, state, tau=tau)
        state = out.state_next
        z_curr = out.z_next

        z_trajs: list[np.ndarray] = []
        rew_trajs: list[np.ndarray] = []
        tile_prob_trajs: list[np.ndarray] = []

        for h in range(horizon):
            z_trajs.append(z_curr.view(w_count, num_samples, d_dim).cpu().numpy())
            rew_trajs.append(out.reward.view(w_count, num_samples).cpu().numpy())
            tile_prob_trajs.append(out.tile_prob.view(w_count, num_samples).cpu().numpy())

            if h < horizon - 1:
                a_next = a_batch[:, context_len + h].unsqueeze(1).expand(
                    w_count, num_samples, 3
                ).reshape(w_count * num_samples, 3)
                out = model.step(z_curr, a_next, state, tau=tau)
                state = out.state_next
                z_curr = out.z_next

    samples = np.stack(z_trajs, axis=2)  # (W, M, H, D)
    scores = score_ensemble_rollouts(samples, targets_np)
    drift_summary = summarize_curve_dict(scores)

    rew_mat = np.stack(rew_trajs, axis=2)  # (W, M, H)
    tile_mat = np.stack(tile_prob_trajs, axis=2)  # (W, M, H)
    cum_rew_per_win = rew_mat.sum(axis=2).mean(axis=1)  # (W,)
    exp_tiles_per_win = tile_mat.sum(axis=2).mean(axis=1)  # (W,)
    pred_tiles_05_per_win = (tile_mat >= 0.5).sum(axis=2).mean(axis=1)

    cal_summary = {
        "dream_mean_cum_reward": float(cum_rew_per_win.mean()),
        "dream_std_cum_reward": float(cum_rew_per_win.std()),
        "dream_mean_expected_tiles": float(exp_tiles_per_win.mean()),
        "dream_std_expected_tiles": float(exp_tiles_per_win.std()),
        "dream_mean_pred_tiles_05": float(pred_tiles_05_per_win.mean()),
    }
    return drift_summary, cal_summary


def evaluate_single_checkpoint(
    model_type: str,
    ckpt_path: Path,
    val_episodes: list[EpisodeLatents],
    train_stats: dict[str, np.ndarray],
    train_mean_reward: float,
    windows: list[tuple[EpisodeLatents, int]],
    seq_len: int,
    batch_size: int,
    context_len: int,
    horizon: int,
    num_samples: int,
    device: torch.device,
    eval_seed: int,
) -> dict[str, Any]:
    """Evaluate one checkpoint for teacher-forced NLL/calibration + 16-sample drift."""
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
        train_gaussian_stats=train_stats,
        compute_full_event_metrics=True,
    )

    real_rew = np.array(
        [float(ep.rewards[s + context_len : s + context_len + horizon].sum()) for ep, s in windows],
        dtype=np.float64,
    )
    real_tiles = np.array(
        [float(ep.tile_event[s + context_len : s + context_len + horizon].sum()) for ep, s in windows],
        dtype=np.float64,
    )

    drift_by_tau: dict[str, Any] = {}
    reward_cal_by_tau: dict[str, Any] = {}
    for tau in (0.1, 0.5, 1.0):
        d_res, r_res = evaluate_model_rollouts(
            model=model,
            windows=windows,
            context_len=context_len,
            horizon=horizon,
            num_samples=num_samples,
            tau=tau,
            device=device,
            seed=eval_seed,
        )
        drift_by_tau[f"tau_{tau}"] = d_res
        reward_cal_by_tau[f"tau_{tau}"] = {
            **r_res,
            "dream_minus_real_reward": float(r_res["dream_mean_cum_reward"] - real_rew.mean()),
            "dream_minus_real_tiles": float(r_res["dream_mean_expected_tiles"] - real_tiles.mean()),
        }

    return {
        "model_type": ckpt.get("model_type", model_type),
        "seed": int(ckpt.get("seed", eval_seed)),
        "checkpoint": str(ckpt_path),
        "best_epoch": int(ckpt.get("epoch", -1)),
        "z_dim": int(ckpt["z_dim"]),
        "num_parameters": int(model.count_parameters()),  # type: ignore[attr-defined]
        "num_windows": len(windows),
        "num_samples_per_window": num_samples,
        "one_step_and_events": one_step,
        "drift": drift_by_tau,
        "reward_calibration": {
            "real_mean_cum_reward": float(real_rew.mean()),
            "real_std_cum_reward": float(real_rew.std()),
            "real_mean_tiles": float(real_tiles.mean()),
            "real_std_tiles": float(real_tiles.std()),
            **reward_cal_by_tau,
        },
    }


def aggregate_seed_reports(
    reports: list[dict[str, Any]], baselines: dict[str, Any]
) -> dict[str, Any]:
    """Aggregate one-step, calibration, and fair multi-sample drift across seeds."""
    def mean_std(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": float(arr.mean()), "std": float(arr.std())}

    scalar_keys = [
        "mdn_nll",
        "ref_marginal_gaussian_nll",
        "ref_persistence_gaussian_nll",
        "reward_mse",
        "constant_reward_mse",
        "reward_mse_ratio",
        "tile_bce",
        "done_bce",
        "tile_pos_rate",
        "tile_mean_pred_prob",
        "tile_ece",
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

    # Aggregate 10-bin reliability table weighted by per-seed bin counts
    num_bins = len(reports[0]["one_step_and_events"]["tile_reliability_bins"])
    rel_agg = []
    for b in range(num_bins):
        bin_entries = [r["one_step_and_events"]["tile_reliability_bins"][b] for r in reports]
        total_cnt = sum(int(e["count"]) for e in bin_entries)
        mean_cnt = total_cnt / len(reports)
        if total_cnt > 0:
            weighted_pred = sum(int(e["count"]) * float(e["mean_pred_prob"]) for e in bin_entries) / total_cnt
            weighted_emp = sum(int(e["count"]) * float(e["empirical_pos_rate"]) for e in bin_entries) / total_cnt
        else:
            weighted_pred = 0.0
            weighted_emp = 0.0
        rel_agg.append(
            {
                "bin": bin_entries[0]["bin"],
                "mean_count": float(mean_cnt),
                "mean_pred_prob": float(weighted_pred),
                "empirical_pos_rate": float(weighted_emp),
            }
        )
    one_step_agg["tile_reliability_bins"] = rel_agg  # type: ignore[assignment]

    # Aggregate drift curves for each tau and metric
    drift_agg: dict[str, Any] = {}
    for tau_key in ("tau_0.1", "tau_0.5", "tau_1.0"):
        drift_agg[tau_key] = {}
        for metric_key in ("single_mse", "mean_mse", "energy_score", "pred_nll"):
            curves = np.stack(
                [r["drift"][tau_key][metric_key]["curve_mean"] for r in reports], axis=0
            )
            m = curves.mean(axis=0)
            s = curves.std(axis=0)
            drift_agg[tau_key][metric_key] = {
                "curve_mean": [float(x) for x in m],
                "curve_std": [float(x) for x in s],
                "horizons": {
                    str(h): mean_std(
                        [r["drift"][tau_key][metric_key]["horizons"][str(h)] for r in reports]
                    )
                    for h in REPORT_HORIZONS
                },
            }

    # Aggregate reward calibration
    rew_cal_agg: dict[str, Any] = {
        "real_mean_cum_reward": reports[0]["reward_calibration"]["real_mean_cum_reward"],
        "real_std_cum_reward": reports[0]["reward_calibration"]["real_std_cum_reward"],
        "real_mean_tiles": reports[0]["reward_calibration"]["real_mean_tiles"],
        "real_std_tiles": reports[0]["reward_calibration"]["real_std_tiles"],
    }
    for tau_key in ("tau_0.1", "tau_0.5", "tau_1.0"):
        rew_cal_agg[tau_key] = {
            k: mean_std([r["reward_calibration"][tau_key][k] for r in reports])
            for k in (
                "dream_mean_cum_reward",
                "dream_mean_expected_tiles",
                "dream_mean_pred_tiles_05",
                "dream_minus_real_reward",
                "dream_minus_real_tiles",
            )
        }

    return {
        "model_type": reports[0]["model_type"],
        "seeds": [r["seed"] for r in reports],
        "best_epochs": [r["best_epoch"] for r in reports],
        "num_parameters": reports[0]["num_parameters"],
        "num_windows": reports[0]["num_windows"],
        "num_samples_per_window": reports[0]["num_samples_per_window"],
        "one_step_and_events": one_step_agg,
        "drift": drift_agg,
        "baselines": baselines,
        "reward_calibration": rew_cal_agg,
    }


def plot_drift_summary(summary: dict[str, Any], out_path: Path) -> None:
    """Plot 4-panel fair drift comparison (h=1..200) across seeds & baselines."""
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.5))
    h_grid = np.arange(1, 201)

    panels = [
        ("single_mse", "Single-Sample MSE (raw)"),
        ("mean_mse", "16-Sample Ensemble Mean MSE (fair vs Mean Latent)"),
        ("energy_score", "Energy Score (16 samples, lower = better)"),
        ("pred_nll", "Predictive Diagonal-Gaussian NLL (16 samples)"),
    ]

    model_styles = [
        ("tau_0.1", "LSTM-MDN tau=0.1", "#1f77b4", "-"),
        ("tau_0.5", "LSTM-MDN tau=0.5", "#2ca02c", "-"),
        ("tau_1.0", "LSTM-MDN tau=1.0", "#d62728", "-"),
    ]
    baseline_styles = [
        ("persistence_gaussian", "Persistence + Gauss RW", "#7f7f7f", "--"),
        ("marginal_gaussian", "Data-Marginal Gauss", "#111111", ":"),
    ]

    for ax, (metric_key, title) in zip(axes.flat, panels):
        for key, label, color, ls in model_styles:
            blk = summary["drift"][key][metric_key]
            m = np.asarray(blk["curve_mean"], dtype=np.float64)
            s = np.asarray(blk["curve_std"], dtype=np.float64)
            ax.plot(h_grid, m, label=label, color=color, linestyle=ls, linewidth=1.8)
            if np.any(s > 0):
                ax.fill_between(h_grid, np.maximum(m - s, -100.0), m + s, color=color, alpha=0.15)

        for bkey, label, color, ls in baseline_styles:
            blk = summary["baselines"][bkey][metric_key]
            m = np.asarray(blk["curve_mean"], dtype=np.float64)
            ax.plot(h_grid, m, label=label, color=color, linestyle=ls, linewidth=1.6)

        if metric_key == "mean_mse":
            m_det_p = np.asarray(summary["baselines"]["persistence_det"]["single_mse"]["curve_mean"])
            m_det_m = np.asarray(summary["baselines"]["mean_latent_det"]["single_mse"]["curve_mean"])
            ax.plot(h_grid, m_det_p, label="Persistence (det)", color="#9467bd", linestyle="-.", linewidth=1.3)
            ax.plot(h_grid, m_det_m, label="Mean Latent (det)", color="#8c564b", linestyle=":", linewidth=1.3)

        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Horizon h (steps)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Stage 2.5 Fair Open-Loop Evaluation (200 fixed val windows, 16 rollouts/window)", fontsize=13)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Stage 2.5 evaluation."""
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
    )
    parser.add_argument("--latents-dir", type=str, default="data/latents")
    parser.add_argument("--splits-file", type=str, default="data/splits.json")
    parser.add_argument("--active-dims-file", type=str, default="data/active_dims.json")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--context-len", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--num-rollouts", type=int, default=200)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--prefix", type=str, default="baseline_lstm")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--eval-seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """Evaluate all checkpoints on unified 200-window protocol and save JSONs + plot."""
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
    _, train_mean_reward = compute_train_baselines(train_episodes)
    train_stats = compute_train_gaussian_stats(train_episodes)

    windows = sample_rollout_windows(
        val_episodes=val_episodes,
        total_len=args.context_len + args.horizon,
        num_windows=args.num_rollouts,
        seed=args.eval_seed,
    )
    baselines = evaluate_stochastic_baselines(
        windows=windows,
        context_len=args.context_len,
        horizon=args.horizon,
        num_samples=args.num_samples,
        train_stats=train_stats,
        seed=args.eval_seed,
    )

    reports: list[dict[str, Any]] = []
    for ckpt_str in args.checkpoints:
        ckpt_path = resolve_path(ckpt_str)
        report = evaluate_single_checkpoint(
            model_type=args.model_type,
            ckpt_path=ckpt_path,
            val_episodes=val_episodes,
            train_stats=train_stats,
            train_mean_reward=train_mean_reward,
            windows=windows,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            context_len=args.context_len,
            horizon=args.horizon,
            num_samples=args.num_samples,
            device=device,
            eval_seed=args.eval_seed,
        )
        report["baselines"] = baselines
        reports.append(report)

        seed_id = report["seed"]
        seed_json = out_dir / f"{args.prefix}_seed{seed_id}.json"
        with open(seed_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        os_m = report["one_step_and_events"]
        logger.info(
            "Seed %d (ep %d): val_NLL=%.4f (marg=%.4f, pers=%.4f) | rew_MSE=%.4f (ratio=%.3f) | "
            "tile PR-AUC=%.4f mean_pred=%.5f actual=%.5f",
            seed_id,
            report["best_epoch"],
            os_m["mdn_nll"],
            os_m["ref_marginal_gaussian_nll"],
            os_m["ref_persistence_gaussian_nll"],
            os_m["reward_mse"],
            os_m["reward_mse_ratio"],
            os_m["tile_pr_auc"],
            os_m["tile_mean_pred_prob"],
            os_m["tile_pos_rate"],
        )

    summary = aggregate_seed_reports(reports, baselines=baselines)
    summary_path = out_dir / f"{args.prefix}_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_path = out_dir / f"{args.prefix}_drift.png"
    plot_drift_summary(summary, plot_path)
    logger.info("Saved summary -> %s and plot -> %s", summary_path, plot_path)


if __name__ == "__main__":
    main()
