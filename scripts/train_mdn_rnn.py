"""Train the baseline LSTM-MDN (MDN-RNN) world model with early stopping."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.latent_seq import (
    LatentSequenceDataset,
    compute_train_baselines,
    load_active_dims,
    load_split_episodes,
)
from src.eval_utils import evaluate_teacher_forced
from src.models.mdn_rnn import MDNRNN, MDNRNNLossWeights
from src.models.vae import resolve_device
from src.utils import ensure_dir, resolve_path, set_seed, setup_logger


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for MDN-RNN training."""
    parser = argparse.ArgumentParser(description="Train baseline LSTM-MDN world model.")
    parser.add_argument("--epochs", type=int, default=60, help="Max training epochs (default: 60).")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience on val NLL (0 disables).")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate (default: 1e-3).")
    parser.add_argument("--seq-len", type=int, default=64, help="Training window length (default: 64).")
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
    parser.add_argument(
        "--max-done-pos-weight",
        type=float,
        default=100.0,
        help="Upper cap on pos_weight for done_terminated BCE (default: 100.0).",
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
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from <out>/mdn_rnn_best.pt (or mdn_rnn_last.pt) up to --epochs.",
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
    _, train_mean_reward = compute_train_baselines(train_episodes)

    model = MDNRNN(z_dim=z_dim, action_dim=3, hidden_size=256, num_gaussians=5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_epoch = 1
    best_val_nll = float("inf")
    best_epoch = 0
    epochs_without_improve = 0
    history: list[dict[str, float]] = []

    if args.resume:
        last_ckpt_path = out_dir / "mdn_rnn_last.pt"
        best_ckpt_path = out_dir / "mdn_rnn_best.pt"
        resume_path = last_ckpt_path if last_ckpt_path.exists() else best_ckpt_path
        if not resume_path.exists():
            raise FileNotFoundError(f"Cannot --resume: no checkpoint found in {out_dir}")
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        resumed_epoch = int(ckpt["epoch"])
        start_epoch = resumed_epoch + 1
        best_val_nll = float(ckpt.get("best_val_mdn_nll", ckpt["val_mdn_nll"]))
        best_epoch = int(ckpt.get("best_epoch", resumed_epoch))

        hist_path = out_dir / "history.json"
        if hist_path.exists():
            with open(hist_path, "r", encoding="utf-8") as f:
                prev_summary = json.load(f)
            history = [
                h for h in prev_summary.get("history", []) if int(h["epoch"]) <= resumed_epoch
            ]
            if history:
                best_val_nll = min(float(h["val_mdn_nll"]) for h in history)
                best_rec = min(history, key=lambda h: float(h["val_mdn_nll"]))
                best_epoch = int(best_rec["epoch"])
                epochs_without_improve = resumed_epoch - best_epoch
        logger.info(
            "Resuming from %s (epoch %d -> %d, best_epoch=%d, best_val_nll=%.4f, patience_used=%d/%d)",
            resume_path,
            resumed_epoch,
            args.epochs,
            best_epoch,
            best_val_nll,
            epochs_without_improve,
            args.patience,
        )

    train_ds = LatentSequenceDataset(
        train_episodes,
        seq_len=args.seq_len,
        seed=args.seed + (start_epoch - 1) * 1000,
        deterministic=False,
        samples_per_epoch=len(train_episodes) * args.windows_per_episode,
        max_done_pos_weight=args.max_done_pos_weight,
    )
    val_ds = LatentSequenceDataset(
        val_episodes,
        seq_len=args.seq_len,
        seed=args.seed,
        deterministic=True,
        val_stride=args.seq_len,
        max_done_pos_weight=args.max_done_pos_weight,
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

    logger.info(
        "Initialized MDNRNN on %s | seed=%d | params=%s | D=%d | train_windows=%d | "
        "val_windows=%d (%d val eps) | done_pos_weight=%.1f (raw=%.1f)",
        device,
        args.seed,
        f"{model.count_parameters():,}",
        z_dim,
        len(train_ds),
        len(val_ds),
        len(val_episodes),
        done_pos_weight,
        train_ds.raw_done_pos_weight,
    )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_steps = 0
        tr_mdn_sum = 0.0
        tr_rew_sum = 0.0
        tr_tile_sum = 0.0
        tr_done_sum = 0.0

        for batch in tqdm(
            train_loader,
            desc=f"Seed {args.seed} | Ep {epoch}/{args.epochs}",
            unit="batch",
            mininterval=3.0,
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

        val_metrics = evaluate_teacher_forced(
            model=model,
            val_loader=val_loader,
            done_pos_weight=done_pos_weight,
            device=device,
            constant_reward_pred=train_mean_reward,
            compute_full_event_metrics=False,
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
            val_metrics["tile_precision_05"],
            val_metrics["tile_recall_05"],
            val_metrics["done_bce"],
        )

        history.append(
            {
                "epoch": float(epoch),
                "elapsed_s": elapsed,
                "train_mdn_nll": tr_mdn,
                "train_reward_mse": tr_rew,
                "train_tile_bce": tr_tile,
                "train_done_bce": tr_done,
                "val_mdn_nll": float(val_metrics["mdn_nll"]),
                "val_reward_mse": float(val_metrics["reward_mse"]),
                "val_tile_bce": float(val_metrics["tile_bce"]),
                "val_done_bce": float(val_metrics["done_bce"]),
                "val_tile_precision_05": float(val_metrics["tile_precision_05"]),
                "val_tile_recall_05": float(val_metrics["tile_recall_05"]),
            }
        )

        if val_metrics["mdn_nll"] < best_val_nll:
            best_val_nll = float(val_metrics["mdn_nll"])
            best_epoch = epoch
            epochs_without_improve = 0
            ckpt_path = out_dir / "mdn_rnn_best.pt"
            torch.save(
                {
                    "model_type": "lstm_mdn",
                    "seed": args.seed,
                    "epoch": epoch,
                    "best_epoch": best_epoch,
                    "best_val_mdn_nll": best_val_nll,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_mdn_nll": best_val_nll,
                    "z_dim": z_dim,
                    "action_dim": 3,
                    "hidden_size": 256,
                    "num_gaussians": 5,
                    "active_dims": active_dims,
                    "done_pos_weight": done_pos_weight,
                    "raw_done_pos_weight": train_ds.raw_done_pos_weight,
                    "loss_weights": {
                        "tile_bce": weights.tile_bce,
                        "reward_mse": weights.reward_mse,
                        "done_bce": weights.done_bce,
                    },
                },
                ckpt_path,
            )
            logger.info("Saved new best checkpoint -> %s (val_mdn_nll=%.4f)", ckpt_path, best_val_nll)
        else:
            epochs_without_improve += 1

        torch.save(
            {
                "model_type": "lstm_mdn",
                "seed": args.seed,
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_val_mdn_nll": best_val_nll,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_mdn_nll": float(val_metrics["mdn_nll"]),
                "z_dim": z_dim,
                "action_dim": 3,
                "hidden_size": 256,
                "num_gaussians": 5,
                "active_dims": active_dims,
                "done_pos_weight": done_pos_weight,
                "raw_done_pos_weight": train_ds.raw_done_pos_weight,
            },
            out_dir / "mdn_rnn_last.pt",
        )

        if args.patience > 0 and epochs_without_improve >= args.patience:
            logger.info(
                "Early stopping triggered at epoch %d (best epoch=%d, val_mdn_nll=%.4f)",
                epoch,
                best_epoch,
                best_val_nll,
            )
            break

    summary = {
        "seed": args.seed,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_mdn_nll": best_val_nll,
        "history": history,
    }
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
