"""Shared teacher-forced evaluation, calibration, and probabilistic scoring utilities."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.base import DynamicsModel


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

    n = len(sorted_scores)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j

    pos_ranks_sum = float(np.sum(ranks[y[order]]))
    return float(
        (pos_ranks_sum - pos_count * (pos_count + 1) / 2.0) / (pos_count * neg_count)
    )


def compute_pr_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute step-wise average precision (PR-AUC) in pure NumPy."""
    y = np.asarray(labels, dtype=bool)
    pos_count = int(np.sum(y))
    if pos_count == 0:
        return float("nan")

    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y[order].astype(np.float64)
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    precisions = tp / ranks
    return float(np.sum(precisions * y_sorted) / pos_count)


def find_best_f1_threshold(
    labels: np.ndarray, scores: np.ndarray
) -> dict[str, float]:
    """Find threshold maximizing F1 over candidate thresholds on val scores."""
    y = np.asarray(labels, dtype=bool)
    pos_total = int(np.sum(y))
    if pos_total == 0:
        return {"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    y_sorted = y[order]

    tp = np.cumsum(y_sorted)
    fp = np.cumsum(~y_sorted)
    distinct = np.r_[np.nonzero(np.diff(sorted_scores))[0], len(sorted_scores) - 1]
    tp_u = tp[distinct].astype(np.float64)
    fp_u = fp[distinct].astype(np.float64)
    thresh_u = sorted_scores[distinct]

    precision = tp_u / np.maximum(tp_u + fp_u, 1.0)
    recall = tp_u / float(pos_total)
    f1 = (2.0 * precision * recall) / np.maximum(precision + recall, 1e-12)

    best_idx = int(np.argmax(f1))
    return {
        "threshold": float(thresh_u[best_idx]),
        "precision": float(precision[best_idx]),
        "recall": float(recall[best_idx]),
        "f1": float(f1[best_idx]),
    }


def compute_reliability_bins(
    labels: np.ndarray, probs: np.ndarray, num_bins: int = 10
) -> tuple[list[dict[str, Any]], float]:
    """Compute a 10-bin calibration table and Expected Calibration Error (ECE)."""
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    total = max(len(p), 1)

    for b in range(num_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == num_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_p = float(np.mean(p[mask]))
            emp_rate = float(np.mean(y[mask]))
            ece += (cnt / total) * abs(mean_p - emp_rate)
        else:
            mean_p = 0.0
            emp_rate = 0.0
        bins.append(
            {
                "bin": f"[{lo:.1f},{hi:.1f}{']' if b == num_bins - 1 else ')'}",
                "count": cnt,
                "mean_pred_prob": mean_p,
                "empirical_pos_rate": emp_rate,
            }
        )
    return bins, float(ece)


def diagonal_gaussian_nll(
    target: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Compute per-sample diagonal Gaussian NLL summed over the last axis ``D``."""
    var = np.maximum(np.square(std.astype(np.float64)), 1e-8)
    diff_sq = np.square(target.astype(np.float64) - mean.astype(np.float64))
    return 0.5 * np.sum(math.log(2.0 * math.pi) + np.log(var) + diff_sq / var, axis=-1)


def score_ensemble_rollouts(
    samples: np.ndarray,
    targets: np.ndarray,
    var_floor: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Compute fair multi-sample drift metrics over ``samples (W, M, H, D)`` and ``targets (W, H, D)``.

    Returns per-(window, horizon) curves of:
    - ``single_mse``: MSE of sample 0 (continuity with raw single-sample MSE)
    - ``mean_mse``: MSE of the M-sample ensemble mean
    - ``energy_score``: strictly proper Energy Score ``E||X - y||_2 - 0.5 E||X - X'||_2``
    - ``pred_nll``: diagonal Gaussian NLL fitted via sample mean & unbiased sample variance (+ var_floor)
    """
    s = samples.astype(np.float64)
    y = targets.astype(np.float64)
    w, m, h, d = s.shape

    single_mse = np.mean(np.square(s[:, 0] - y), axis=-1)  # (W, H)

    s_mean = np.mean(s, axis=1)  # (W, H, D)
    mean_mse = np.mean(np.square(s_mean - y), axis=-1)

    # Energy score: term1 = mean_m ||x_m - y||_2; term2 = 0.5 * mean_{m != m'} ||x_m - x_m'||_2
    term1 = np.mean(np.linalg.norm(s - y[:, np.newaxis, :, :], axis=-1), axis=1)  # (W, H)
    # Pairwise distances shape: (W, H, M, M)
    s_whmd = np.transpose(s, (0, 2, 1, 3))  # (W, H, M, D)
    diffs = s_whmd[:, :, :, np.newaxis, :] - s_whmd[:, :, np.newaxis, :, :]
    pair_norms = np.linalg.norm(diffs, axis=-1)  # (W, H, M, M)
    term2 = 0.5 * np.sum(pair_norms, axis=(-2, -1)) / max(m * (m - 1), 1)
    energy_score = term1 - term2

    # Unbiased sample variance across M samples with small floor for tight tau=0.1
    s_var = np.var(s, axis=1, ddof=1) + var_floor  # (W, H, D)
    pred_nll = 0.5 * np.sum(
        math.log(2.0 * math.pi) + np.log(s_var) + np.square(y - s_mean) / s_var,
        axis=-1,
    )

    return {
        "single_mse": single_mse,
        "mean_mse": mean_mse,
        "energy_score": energy_score,
        "pred_nll": pred_nll,
    }


def evaluate_teacher_forced(
    model: DynamicsModel,
    val_loader: DataLoader,
    done_pos_weight: float,
    device: torch.device,
    constant_reward_pred: float = 0.0,
    train_gaussian_stats: Optional[dict[str, np.ndarray]] = None,
    compute_full_event_metrics: bool = True,
) -> dict[str, Any]:
    """Shared teacher-forced one-step evaluation used by both train and eval scripts."""
    model.eval()
    total_steps = 0
    mdn_sum = 0.0
    rew_sum = 0.0
    const_rew_sum = 0.0
    tile_bce_sum = 0.0
    done_bce_sum = 0.0
    marginal_nll_sum = 0.0
    persist_nll_sum = 0.0
    tp = fp = fn = 0

    all_tile_probs: list[np.ndarray] = []
    all_tile_targets: list[np.ndarray] = []

    with torch.no_grad():
        for batch in val_loader:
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
            const_mse = torch.mean((reward_target - constant_reward_pred) ** 2)
            const_rew_sum += float(const_mse.item()) * n
            tile_bce_sum += float(out["tile_bce"].item()) * n
            done_bce_sum += float(out["done_bce"].item()) * n

            if train_gaussian_stats is not None:
                zt_np = z_target.cpu().numpy()
                zi_np = z_in.cpu().numpy()
                marg_nll = diagonal_gaussian_nll(
                    zt_np, train_gaussian_stats["mean_mu"], train_gaussian_stats["std_z"]
                )
                pers_nll = diagonal_gaussian_nll(
                    zt_np, zi_np, train_gaussian_stats["std_z_res"]
                )
                marginal_nll_sum += float(np.sum(marg_nll))
                persist_nll_sum += float(np.sum(pers_nll))

            probs = out["tile_prob"]
            preds = probs >= 0.5
            trues = tile_target >= 0.5
            tp += int((preds & trues).sum().item())
            fp += int((preds & ~trues).sum().item())
            fn += int((~preds & trues).sum().item())

            if compute_full_event_metrics:
                all_tile_probs.append(probs.cpu().numpy().ravel())
                all_tile_targets.append(tile_target.cpu().numpy().ravel())

    reward_mse = rew_sum / total_steps
    const_reward_mse = const_rew_sum / total_steps
    metrics: dict[str, Any] = {
        "val_steps": float(total_steps),
        "mdn_nll": mdn_sum / total_steps,
        "reward_mse": reward_mse,
        "constant_reward_mse": const_reward_mse,
        "reward_mse_ratio": reward_mse / max(const_reward_mse, 1e-12),
        "tile_bce": tile_bce_sum / total_steps,
        "done_bce": done_bce_sum / total_steps,
        "tile_precision_05": tp / max(tp + fp, 1),
        "tile_recall_05": tp / max(tp + fn, 1),
    }

    if train_gaussian_stats is not None:
        metrics["ref_marginal_gaussian_nll"] = marginal_nll_sum / total_steps
        metrics["ref_persistence_gaussian_nll"] = persist_nll_sum / total_steps

    if compute_full_event_metrics and all_tile_probs:
        p_arr = np.concatenate(all_tile_probs)
        t_arr = np.concatenate(all_tile_targets) > 0.5
        best_f1 = find_best_f1_threshold(t_arr, p_arr)
        rel_bins, ece = compute_reliability_bins(t_arr, p_arr, num_bins=10)
        metrics.update(
            {
                "tile_pos_rate": float(np.mean(t_arr)),
                "tile_mean_pred_prob": float(np.mean(p_arr)),
                "tile_ece": ece,
                "tile_reliability_bins": rel_bins,
                "tile_roc_auc": compute_roc_auc(t_arr, p_arr),
                "tile_pr_auc": compute_pr_auc(t_arr, p_arr),
                "tile_best_threshold": best_f1["threshold"],
                "tile_best_precision": best_f1["precision"],
                "tile_best_recall": best_f1["recall"],
                "tile_best_f1": best_f1["f1"],
            }
        )

    return metrics
