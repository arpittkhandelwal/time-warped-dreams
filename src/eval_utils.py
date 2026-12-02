"""Shared teacher-forced evaluation and binary event metric utilities."""

from __future__ import annotations

from typing import Any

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
    return float((pos_ranks_sum - pos_count * (pos_count + 1) / 2.0) / (pos_count * neg_count))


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
    # Average precision sums precision at every positive example divided by total positives
    return float(np.sum(precisions * y_sorted) / pos_count)


def find_best_f1_threshold(
    labels: np.ndarray, scores: np.ndarray
) -> dict[str, float]:
    """Find threshold maximizing F1 over candidate thresholds on val scores."""
    y = np.asarray(labels, dtype=bool)
    pos_total = int(np.sum(y))
    if pos_total == 0:
        return {"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Evaluate exact precision-recall curve points at score changes
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    y_sorted = y[order]

    tp = np.cumsum(y_sorted)
    fp = np.cumsum(~y_sorted)
    # Keep only the last occurrence of each unique score so ties share one threshold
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


def evaluate_teacher_forced(
    model: DynamicsModel,
    val_loader: DataLoader,
    done_pos_weight: float,
    device: torch.device,
    constant_reward_pred: float = 0.0,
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

    if compute_full_event_metrics and all_tile_probs:
        p_arr = np.concatenate(all_tile_probs)
        t_arr = np.concatenate(all_tile_targets) > 0.5
        best_f1 = find_best_f1_threshold(t_arr, p_arr)
        metrics.update(
            {
                "tile_pos_rate": float(np.mean(t_arr)),
                "tile_roc_auc": compute_roc_auc(t_arr, p_arr),
                "tile_pr_auc": compute_pr_auc(t_arr, p_arr),
                "tile_best_threshold": best_f1["threshold"],
                "tile_best_precision": best_f1["precision"],
                "tile_best_recall": best_f1["recall"],
                "tile_best_f1": best_f1["f1"],
            }
        )

    return metrics
