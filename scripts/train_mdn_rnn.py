"""Train the baseline LSTM-MDN (MDN-RNN) world model on active latent sequences."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.latent_seq import (
    LatentSequenceDataset,
    load_active_dims,
    load_split_episodes,
)
from src.models.mdn_rnn import MDNRNN, MDNRNNLossWeights
from src.models.vae import resolve_device
from src.utils import ensure_dir, resolve_path, set_seed, setup_logger


def evaluate_epoch(
    model: MDNRNN,
    val_loader: DataLoader,
    done_pos_weight: float,
    weights: MDNRNNLossWeights,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate validation losses and tile-event precision/recall."""
    model.eval()
    total_steps = 0
    mdn_sum = 0.0
    rew_sum = 0.0
    tile_bce_sum = 0.0
    done_bce_sum = 0.0
    tp = fp = fn = 0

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
                weights=weights,
            )

            n = z_in.shape[0] * z_in.shape[1]
            total_steps += n
            mdn_sum += float(out["mdn_nll"].item()) * n
            rew_sum += float(out["reward_mse"].item()) * n
            tile_bce_sum += float(out["tile_bce"].item()) * n
            done_bce_sum += float(out["done_bce"].item()) * n

            preds = out["tile_prob"] >= 0.5
            trues = tile_target >= 0.5
            tp += int((preds & trues).sum().item())
            fp += int((preds & ~trues).sum().item())
            fn += int((~preds & trues).sum().item())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "mdn_nll": mdn_sum / total_steps,
        "reward_mse": rew_sum / total_steps,
        "tile_bce": tile_bce_sum / total_steps,
        "done_bce": done_bce_sum / total_steps,
        "tile_precision": precision,
        "tile_recall": recall,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for MDN-RNN training."""
    parser = argparse.ArgumentParser(description="Train baseline LSTM-MDN world model.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--seq-len", type=int, default=64, help="Training window length.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device: auto, mps, cpu, or cuda (default: auto).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="checkpoints/mdn_rnn",
        help="Output directory for checkpoints and history (default: checkpoints/mdn_rnn).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional episode cap (split 90/10) for smoke tests.",
    )
    parser.add_argument(
        "--windows-per-episode",
        type=int,
        default=16,
        help="Random windows sampled per train episode per epoch (default: 16).",
    )
    parser.add_argument("--w-tile", type=float, default=1.0, help="Weight for tile BCE loss.")
    parser.add_argument("--w-reward", type=float, default=1.0, help="Weight for reward MSE loss.")
    parser.add_argument("--w-done", type=float, default=0.5, help="Weight for done BCE loss.")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm clip.")
    parser.add_argument(
        "--latents-dir",
        type=str,
        default="data/latents",
        help="Directory with latent episode_*.npz files.",
    )
    parser.add_argument(
        "--splits-file",
        type=str,
        default="data/splits.json",
        help="Path to data/splits.json.",
    )
    parser.add_argument(
        "--active-dims-file",
        type=str,
        default="data/active_dims.json",
        help="Path to data/active_dims.json.",
    )
    return parser.parse_args()


def main() -> None:
    """Train MDN-RNN, log metrics, and save best checkpoint by val MDN NLL."""
    args = parse_args()
    logger = setup_logger("train_mdn_rnn")
    set_seed(args.seed)

    device = resolve_device(args.device)
    latents_dir = resolve_path(args.latents_dir)
    splits_path = resolve_path(args.splits_file)
    active_dims_path = resolve_path(args.active_dims_file)
    out_dir = ensure_dir(resolve_path(args.out))

    active_dims = load_active_dims(active_dims_path)
    z_dim = len(active_dims)

    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    train_ids = [int(x) for x in splits["train"]]
    val_ids = [int(x) for x in splits["val"]]

    if args.max_episodes is not None:
        n_val = max(1, int(round(args.max_episodes * 0.1)))
        n_train = max(1, args.max_episodes - n_val)
        train_ids = train_ids[:n_train]
        val_ids = val_ids[:n_val]
        logger.info(
            "Smoke-test cap active: %d train episodes, %d val episodes.",
            len(train_ids),
            len(val_ids),
        )

    train_episodes = load_split_episodes(latents_dir, train_ids, active_dims)
    val_episodes = load_split_episodes(latents_dir, val_ids, active_dims)

    train_ds = LatentSequenceDataset(
        train_episodes,
        seq_len=args.seq_len,
        seed=args.seed,
        deterministic=False,
        samples_per_epoch=len(train_episodes) * args.windows_per_episode,
    )
    val_ds = LatentSequenceDataset(
        val_episodes,
        seq_len=args.seq_len,
        seed=args.seed,
        deterministic=True,
        val_stride=args.seq_len,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    weights = MDNRNNLossWeights(
        tile_bce=args.w_tile, reward_mse=args.w_reward, done_bce=args.w_done
    )
    done_pos_weight = train_ds.done_pos_weight

    model = MDNRNN(z_dim=z_dim, action_dim=3, hidden_size=256, num_gaussians=5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    logger.info(
        "Initialized MDNRNN on %s | params=%s | D=%d | train_windows=%d | val_windows=%d | done_pos_weight=%.1f",
        device,
        f"{model.count_parameters():,}",
        z_dim,
        len(train_ds),
        len(val_ds),
        done_pos_weight,
    )

    best_val_nll = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_steps = 0
        tr_mdn_sum = 0.0
        tr_rew_sum = 0.0
        tr_tile_sum = 0.0
        tr_done_sum = 0.0

        for batch in tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{args.epochs}",
            unit="batch",
            mininterval=2.0,
        ):
            z_in = batch["z_in"].to(device)
            a_in = batch["a_in"].to(device)
            z_target = batch["z_target"].to(device)
            tile_target = batch["tile_target"].to(device)
            reward_target = batch["reward_target"].to(device)
            done_target = batch["done_target"].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model.evaluate_sequence(
                z_seq=z_in,
                action_seq=a_in,
                z_target=z_target,
                tile_target=tile_target,
                reward_target=reward_target,
                done_target=done_target,
                done_pos_weight=done_pos_weight,
                weights=weights,
            )
            out["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            n = z_in.shape[0] * z_in.shape[1]
            tr_steps += n
            tr_mdn_sum += float(out["mdn_nll"].item()) * n
            tr_rew_sum += float(out["reward_mse"].item()) * n
            tr_tile_sum += float(out["tile_bce"].item()) * n
            tr_done_sum += float(out["done_bce"].item()) * n

        val_metrics = evaluate_epoch(
            model=model,
            val_loader=val_loader,
            done_pos_weight=done_pos_weight,
            weights=weights,
            device=device,
        )
        elapsed = time.perf_counter() - t0

        tr_mdn = tr_mdn_sum / tr_steps
        tr_rew = tr_rew_sum / tr_steps
        tr_tile = tr_tile_sum / tr_steps
        tr_done = tr_done_sum / tr_steps

        logger.info(
            "Epoch %d/%d (%.2fs) | train: mdn_nll=%.4f rew_mse=%.4f tile_bce=%.4f done_bce=%.4f | "
            "val: mdn_nll=%.4f rew_mse=%.4f tile_bce=%.4f (P=%.3f R=%.3f) done_bce=%.4f",
            epoch,
            args.epochs,
            elapsed,
            tr_mdn,
            tr_rew,
            tr_tile,
            tr_done,
            val_metrics["mdn_nll"],
            val_metrics["reward_mse"],
            val_metrics["tile_bce"],
            val_metrics["tile_precision"],
            val_metrics["tile_recall"],
            val_metrics["done_bce"],
        )

        record = {
            "epoch": float(epoch),
            "elapsed_s": elapsed,
            "train_mdn_nll": tr_mdn,
            "train_reward_mse": tr_rew,
            "train_tile_bce": tr_tile,
            "train_done_bce": tr_done,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(record)

        if val_metrics["mdn_nll"] < best_val_nll:
            best_val_nll = val_metrics["mdn_nll"]
            ckpt_path = out_dir / "mdn_rnn_best.pt"
            torch.save(
                {
                    "model_type": "lstm_mdn",
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_mdn_nll": best_val_nll,
                    "z_dim": z_dim,
                    "action_dim": 3,
                    "hidden_size": 256,
                    "num_gaussians": 5,
                    "active_dims": active_dims,
                    "done_pos_weight": done_pos_weight,
                    "loss_weights": {
                        "tile_bce": weights.tile_bce,
                        "reward_mse": weights.reward_mse,
                        "done_bce": weights.done_bce,
                    },
                },
                ckpt_path,
            )
            logger.info("Saved new best checkpoint -> %s (val_mdn_nll=%.4f)", ckpt_path, best_val_nll)

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
