"""Stage 2.7 / 5: Train a linear world-model controller inside DreamEnv via CMA-ES.

Optimizes ``a = squash(W [z_t, h_t] + b)`` (807 params) entirely inside the learned
world model (no real-environment gradients or reward queries during CMA-ES updates).
Evaluates candidates periodically on 128 fixed virtual start states x 2 rollouts (strict
selection criterion), logs 8-episode real monitoring every 20 generations, and runs a
comprehensive paired real evaluation + dream exploitation analysis at the end.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import cma
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_dynamics import load_dynamics_model
from src.calibration import IsotonicCalibrator
from src.collect_data import SmoothedRandomPolicy
from src.data.latent_seq import EpisodeLatents, load_active_dims, load_v1_v2_splits
from src.dream_env import decode_active_latents, pick_onroad_r2_starts, save_filmstrip
from src.models.base import DynamicsModel
from src.models.controller import LinearController
from src.models.vae import ConvVAE, resolve_device
from src.real_eval import (
    compute_recorded_r2_window_stats,
    evaluate_controller_real,
    evaluate_reference_policies_real,
)
from src.road_utils import compute_on_road_mask
from src.utils import ensure_dir, resolve_path, set_seed, setup_logger


def bootstrap_mean_ci(
    values: np.ndarray | list[float], n_boot: int = 10000, seed: int = 999
) -> dict[str, Any]:
    """Compute bootstrap 95% CI of the mean for a 1D sample array."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def sample_dream_starts(
    episodes: list[EpisodeLatents],
    num_starts: int,
    context_steps: int,
    rng: np.random.Generator,
) -> list[tuple[EpisodeLatents, int]]:
    """Sample ``num_starts`` random ``(episode, start_step)`` windows from ``episodes``."""
    eligible = [ep for ep in episodes if len(ep.mu) > context_steps]
    if not eligible:
        raise ValueError("No episodes long enough for context_steps.")
    starts: list[tuple[EpisodeLatents, int]] = []
    for _ in range(num_starts):
        ep = eligible[int(rng.integers(0, len(eligible)))]
        max_start = len(ep.mu) - (context_steps + 1)
        start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        starts.append((ep, start))
    return starts


def _expand_state(state: Any, num_candidates: int) -> Any:
    """Repeat a ``(B=R, ...)`` model state across ``P`` candidates -> ``(P * R, ...)``."""
    if isinstance(state, tuple):
        return tuple(
            s.unsqueeze(1)
            .expand(s.shape[0], num_candidates, s.shape[1], s.shape[2])
            .reshape(s.shape[0], num_candidates * s.shape[1], s.shape[2])
            .contiguous()
            for s in state
        )
    return (
        state.unsqueeze(0)
        .expand(num_candidates, state.shape[0], state.shape[1])
        .reshape(num_candidates * state.shape[0], state.shape[1])
        .contiguous()
    )


def _extract_hidden(state: Any, batch_size: int) -> torch.Tensor:
    """Extract current hidden vector ``(B, H)`` from model state."""
    if isinstance(state, tuple):
        return state[0].squeeze(0).reshape(batch_size, -1)
    return state.reshape(batch_size, -1)


def warmup_starts_batch(
    model: DynamicsModel,
    starts: list[tuple[EpisodeLatents, int]],
    context_steps: int,
    tau: float,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, Any]:
    """Warm up the dynamics model over ``K`` real context frames for ``R`` starts."""
    num_starts = len(starts)
    z_dim = starts[0][0].mu.shape[1]

    z_ctx = np.empty((num_starts, context_steps, z_dim), dtype=np.float32)
    a_ctx = np.empty((num_starts, context_steps, 3), dtype=np.float32)
    z0_np = np.empty((num_starts, z_dim), dtype=np.float32)

    for idx, (ep, start) in enumerate(starts):
        s_end = start + context_steps
        eps = rng.standard_normal(size=(context_steps + 1, z_dim)).astype(np.float32)
        z_slice = ep.mu[start : s_end + 1] + ep.std[start : s_end + 1] * eps
        z_ctx[idx] = z_slice[:context_steps]
        a_ctx[idx] = ep.actions[start:s_end]
        z0_np[idx] = z_slice[context_steps]

    z_ctx_t = torch.from_numpy(z_ctx).to(device)
    a_ctx_t = torch.from_numpy(a_ctx).to(device)
    z0_t = torch.from_numpy(z0_np).to(device)

    state = model.init_state(batch_size=num_starts, device=device)
    with torch.no_grad():
        for k in range(context_steps):
            out = model.step(z_ctx_t[:, k], a_ctx_t[:, k], state, tau=tau)
            state = out.state_next
    return z0_t, state


def rollout_dream_population(
    model: DynamicsModel,
    flat_pop: np.ndarray,
    starts: list[tuple[EpisodeLatents, int]],
    context_steps: int,
    horizon: int,
    tau: float,
    calibrator: IsotonicCalibrator,
    mean_tile_bonus: float,
    rng: np.random.Generator,
    device: torch.device,
    return_trajectories: bool = False,
    return_details: bool = False,
) -> dict[str, Any]:
    """Run vectorized ``(P * R)`` 200-step dream rollouts with no early termination."""
    pop_size = len(flat_pop)
    num_starts = len(starts)
    batch_total = pop_size * num_starts
    z_dim = starts[0][0].mu.shape[1]

    z0_r, state0_r = warmup_starts_batch(
        model=model,
        starts=starts,
        context_steps=context_steps,
        tau=tau,
        rng=rng,
        device=device,
    )

    z = (
        z0_r.unsqueeze(0)
        .expand(pop_size, num_starts, z_dim)
        .reshape(batch_total, z_dim)
        .contiguous()
    )
    state = _expand_state(state0_r, pop_size)

    tile_probs_steps = torch.empty((horizon, batch_total), dtype=torch.float32, device=device)
    head_rewards_steps = (
        torch.empty((horizon, batch_total), dtype=torch.float32, device=device)
        if return_details
        else None
    )
    actions_steps = (
        torch.empty((horizon, batch_total, 3), dtype=torch.float32, device=device)
        if return_details
        else None
    )
    traj_list: Optional[list[np.ndarray]] = (
        [z0_r.detach().cpu().numpy()] if return_trajectories else None
    )

    with torch.no_grad():
        for step_idx in range(horizon):
            h = _extract_hidden(state, batch_total)
            actions_pr = LinearController.batched_forward(
                flat_pop=flat_pop,
                z=z.view(pop_size, num_starts, z_dim),
                h=h.view(pop_size, num_starts, -1),
            )
            actions_flat = actions_pr.reshape(batch_total, 3)
            out = model.step(z, actions_flat, state, tau=tau)
            tile_probs_steps[step_idx] = out.tile_prob
            if head_rewards_steps is not None:
                head_rewards_steps[step_idx] = out.reward
            if actions_steps is not None:
                actions_steps[step_idx] = actions_flat
            z = out.z_next
            state = out.state_next
            if traj_list is not None:
                traj_list.append(z[:num_starts].detach().cpu().numpy())

    tile_probs_np = tile_probs_steps.cpu().numpy().reshape(horizon, pop_size, num_starts)
    cal_probs = calibrator.predict(tile_probs_np)
    step_rewards = cal_probs * mean_tile_bonus - 0.1
    returns = step_rewards.sum(axis=0).astype(np.float64)  # (P, R)

    result: dict[str, Any] = {"returns": returns}
    if traj_list is not None:
        result["trajectories"] = np.stack(traj_list, axis=1)  # (R, horizon + 1, D)
    if return_details:
        assert head_rewards_steps is not None and actions_steps is not None
        cal_single = cal_probs[:, 0, :]  # (horizon, R)
        raw_single = tile_probs_np[:, 0, :]
        acts_np = actions_steps.cpu().numpy().reshape(horizon, pop_size, num_starts, 3)[:, 0]
        head_np = head_rewards_steps.cpu().numpy().reshape(horizon, pop_size, num_starts)[:, 0]
        expected_tiles_per_rollout = cal_single.sum(axis=0)
        result["details"] = {
            "expected_tiles_per_rollout": expected_tiles_per_rollout,
            "base_penalty_sum": float(-0.1 * horizon),
            "expected_tile_credit_mean": float(np.mean(expected_tiles_per_rollout * mean_tile_bonus)),
            "dream_expected_tiles_mean": float(np.mean(expected_tiles_per_rollout)),
            "dream_expected_tiles_std": float(np.std(expected_tiles_per_rollout)),
            "mean_raw_tile_prob": float(np.mean(raw_single)),
            "mean_cal_tile_prob": float(np.mean(cal_single)),
            "cal_tile_prob_first50": float(np.mean(cal_single[:50])),
            "cal_tile_prob_last50": float(np.mean(cal_single[-50:])),
            "dream_head_reward_mean": float(np.mean(head_np.sum(axis=0))),
            "mean_steer": float(np.mean(acts_np[:, :, 0])),
            "mean_abs_steer": float(np.mean(np.abs(acts_np[:, :, 0]))),
            "mean_gas": float(np.mean(acts_np[:, :, 1])),
            "mean_brake": float(np.mean(acts_np[:, :, 2])),
        }
    return result


def evaluate_dream_fixed_action_or_policy(
    model: DynamicsModel,
    starts: list[tuple[EpisodeLatents, int]],
    context_steps: int,
    horizon: int,
    tau: float,
    calibrator: IsotonicCalibrator,
    mean_tile_bonus: float,
    policy_kind: str,
    rng: np.random.Generator,
    device: torch.device,
    rollouts_per_start: int = 2,
) -> dict[str, Any]:
    """Evaluate ``constant`` or ``smoothed_random`` in dream on paired fixed starts."""
    starts_expanded = [s for s in starts for _ in range(rollouts_per_start)]
    num_total = len(starts_expanded)
    z, state = warmup_starts_batch(
        model=model,
        starts=starts_expanded,
        context_steps=context_steps,
        tau=tau,
        rng=rng,
        device=device,
    )

    if policy_kind == "smoothed_random":
        sr_policies = [
            SmoothedRandomPolicy(np.random.default_rng(int(rng.integers(0, 2**31 - 1))))
            for _ in range(num_total)
        ]
    elif policy_kind == "constant":
        const_action = torch.tensor([0.0, 0.3, 0.0], dtype=torch.float32, device=device).expand(
            num_total, 3
        )
    else:
        raise ValueError(f"Unsupported dream reference policy: {policy_kind}")

    tile_probs_steps = torch.empty((horizon, num_total), dtype=torch.float32, device=device)
    with torch.no_grad():
        for step_idx in range(horizon):
            if policy_kind == "constant":
                actions = const_action
            else:
                acts_np = np.stack([p.sample_action() for p in sr_policies], axis=0).astype(
                    np.float32
                )
                actions = torch.from_numpy(acts_np).to(device)
            out = model.step(z, actions, state, tau=tau)
            tile_probs_steps[step_idx] = out.tile_prob
            z = out.z_next
            state = out.state_next

    cal_probs = calibrator.predict(tile_probs_steps.cpu().numpy())
    returns_all = (cal_probs * mean_tile_bonus - 0.1).sum(axis=0)
    per_start_returns = returns_all.reshape(len(starts), rollouts_per_start).mean(axis=1)
    per_start_tiles = (
        cal_probs.sum(axis=0).reshape(len(starts), rollouts_per_start).mean(axis=1)
    )
    ci = bootstrap_mean_ci(per_start_returns, seed=888)
    return {
        "num_starts": len(starts),
        "rollouts_per_start": rollouts_per_start,
        "mean_reward": float(np.mean(per_start_returns)),
        "std_reward": float(np.std(per_start_returns)),
        "ci95_low": ci["ci95_low"],
        "ci95_high": ci["ci95_high"],
        "mean_expected_tiles": float(np.mean(per_start_tiles)),
        "per_start_returns": [float(v) for v in per_start_returns],
    }


def evaluate_dream_on_real_start_contexts(
    model: DynamicsModel,
    vae: ConvVAE,
    active_dims: list[int],
    flat_params: np.ndarray,
    start_contexts: list[dict[str, np.ndarray]],
    horizon: int,
    tau: float,
    calibrator: IsotonicCalibrator,
    mean_tile_bonus: float,
    device: torch.device,
    rollouts_per_start: int = 4,
) -> dict[str, Any]:
    """Run paired dream rollouts from the EXACT same t=50..60 real-episode start contexts."""
    num_real = len(start_contexts)
    context_steps = start_contexts[0]["z_ctx"].shape[0]
    z_dim = start_contexts[0]["z_ctx"].shape[1]

    z_ctx = np.stack([c["z_ctx"] for c in start_contexts], axis=0)  # (N, K, D)
    a_ctx = np.stack([c["a_ctx"] for c in start_contexts], axis=0)  # (N, K, 3)
    z0_np = np.stack([c["z0"] for c in start_contexts], axis=0)  # (N, D)

    z_ctx_t = torch.from_numpy(z_ctx).to(device)
    a_ctx_t = torch.from_numpy(a_ctx).to(device)
    z0_t = torch.from_numpy(z0_np).to(device)

    state = model.init_state(batch_size=num_real, device=device)
    with torch.no_grad():
        for k in range(context_steps):
            out = model.step(z_ctx_t[:, k], a_ctx_t[:, k], state, tau=tau)
            state = out.state_next

    # Repeat each real start `rollouts_per_start` times cleanly
    batch_total = num_real * rollouts_per_start
    z = (
        z0_t.unsqueeze(1)
        .expand(num_real, rollouts_per_start, z_dim)
        .reshape(batch_total, z_dim)
        .contiguous()
    )
    if isinstance(state, tuple):
        state = tuple(
            s.unsqueeze(2)
            .expand(s.shape[0], s.shape[1], rollouts_per_start, s.shape[2])
            .reshape(s.shape[0], batch_total, s.shape[2])
            .contiguous()
            for s in state
        )
    else:
        state = (
            state.unsqueeze(1)
            .expand(state.shape[0], rollouts_per_start, state.shape[1])
            .reshape(batch_total, state.shape[1])
            .contiguous()
        )

    flat_pop = flat_params[np.newaxis, :]
    tile_probs_steps = torch.empty((horizon, batch_total), dtype=torch.float32, device=device)
    actions_steps = torch.empty((horizon, batch_total, 3), dtype=torch.float32, device=device)
    sample_step_indices = (0, 66, 133, horizon - 1)
    decoded_road_fractions: list[float] = []

    torch.manual_seed(98765)
    with torch.no_grad():
        for step_idx in range(horizon):
            h = _extract_hidden(state, batch_total)
            actions_pr = LinearController.batched_forward(
                flat_pop=flat_pop,
                z=z.view(1, batch_total, z_dim),
                h=h.view(1, batch_total, -1),
            )
            actions_flat = actions_pr.reshape(batch_total, 3)
            out = model.step(z, actions_flat, state, tau=tau)
            tile_probs_steps[step_idx] = out.tile_prob
            actions_steps[step_idx] = actions_flat
            z = out.z_next
            state = out.state_next
            if step_idx in sample_step_indices:
                imgs_np = (decode_active_latents(vae, z.cpu().numpy(), active_dims, device) * 255.0).astype(
                    np.uint8
                )
                on_road_mask, _ = compute_on_road_mask(imgs_np)
                decoded_road_fractions.append(float(np.mean(on_road_mask)))

    cal_probs = calibrator.predict(tile_probs_steps.cpu().numpy()).reshape(
        horizon, num_real, rollouts_per_start
    )
    returns = (cal_probs * mean_tile_bonus - 0.1).sum(axis=0).mean(axis=1)  # (num_real,)
    exp_tiles = cal_probs.sum(axis=0).mean(axis=1)  # (num_real,)
    acts_np = actions_steps.cpu().numpy().reshape(horizon, batch_total, 3)

    return {
        "num_real_starts": int(num_real),
        "rollouts_per_start": int(rollouts_per_start),
        "dream_mean_reward": float(np.mean(returns)),
        "dream_std_reward": float(np.std(returns)),
        "dream_mean_expected_tiles": float(np.mean(exp_tiles)),
        "dream_std_expected_tiles": float(np.std(exp_tiles)),
        "per_start_dream_reward": [float(v) for v in returns],
        "per_start_dream_tiles": [float(v) for v in exp_tiles],
        "dream_decoded_on_road": float(np.mean(decoded_road_fractions)),
        "dream_mean_abs_steer": float(np.mean(np.abs(acts_np[:, :, 0]))),
        "dream_mean_gas": float(np.mean(acts_np[:, :, 1])),
        "dream_mean_brake": float(np.mean(acts_np[:, :, 2])),
    }


def save_real_episode_grid(
    frames: list[np.ndarray],
    rewards: list[float],
    speeds: list[float],
    out_path: Path,
    tau: float,
    cma_seed: int,
    real_seed: int,
    start_t: int = 60,
) -> None:
    """Save a 4x4 grid of 16 evenly spaced frames from a real controller rollout."""
    if len(frames) < 16:
        raise ValueError(f"Expected >= 16 captured frames, got {len(frames)}")
    indices = np.linspace(0, len(frames) - 1, num=16, dtype=int)
    cum_rewards = np.cumsum(rewards)

    fig, axes = plt.subplots(4, 4, figsize=(10.5, 11.0))
    for plot_idx, frame_idx in enumerate(indices):
        r = plot_idx // 4
        c = plot_idx % 4
        ax = axes[r, c]
        ax.imshow(frames[frame_idx])
        ax.set_title(
            f"t={start_t + int(frame_idx)} | R={cum_rewards[frame_idx]:+.1f} | v={speeds[frame_idx]:.1f}",
            fontsize=8.2,
        )
        ax.axis("off")

    fig.suptitle(
        f"Real CarRacing (seed={real_seed}, tau={tau:g}, cma_seed={cma_seed}, total R={cum_rewards[-1]:+.1f})",
        fontsize=11.5,
    )
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a linear controller in DreamEnv via CMA-ES.")
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--popsize", type=int, default=64)
    parser.add_argument("--rollouts-per-candidate", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--context-steps", type=int, default=10)
    parser.add_argument("--sigma0", type=float, default=0.5)
    parser.add_argument("--virtual-eval-every", type=int, default=10)
    parser.add_argument("--real-eval-every", type=int, default=20)
    parser.add_argument("--virtual-eval-starts", type=int, default=128)
    parser.add_argument("--virtual-rollouts-per-start", type=int, default=2)
    parser.add_argument("--real-monitor-episodes", type=int, default=8)
    parser.add_argument("--real-eval-episodes", type=int, default=20)
    parser.add_argument("--real-eval-seed-base", type=int, default=10000)
    parser.add_argument("--real-monitor-seed-base", type=int, default=20000)
    parser.add_argument("--ckpt", type=str, default="checkpoints/mdn_rnn_v2/seed43/mdn_rnn_best.pt")
    parser.add_argument("--vae", type=str, default="checkpoints/vae/vae_best.pt")
    parser.add_argument("--calibrator", type=str, default="checkpoints/mdn_rnn_v2/tile_calibrator_r2.json")
    parser.add_argument("--active-dims", type=str, default="data/active_dims.json")
    parser.add_argument("--splits", type=str, default="data/splits_v2.json")
    parser.add_argument("--latents-v1", type=str, default="data/latents")
    parser.add_argument("--latents-r2", type=str, default="data/latents_r2")
    parser.add_argument("--rollouts-r2", type=str, default="data/rollouts_r2")
    parser.add_argument("--out", type=str, default="checkpoints/ctrl_baseline")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument(
        "--real-refs-cache",
        type=str,
        default="results/real_reference_policies_20seeds.json",
        help="Optional cache path so identical 20-seed real ref evals run once across the suite.",
    )
    parser.add_argument("--save-plots", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    tau_tag = f"tau{args.tau:g}"
    run_tag = f"{tau_tag}_seed{args.seed}"
    out_dir = resolve_path(args.out) / run_tag
    results_dir = resolve_path(args.results_dir)
    ensure_dir(out_dir)
    ensure_dir(results_dir)

    logger = setup_logger(f"train_controller_{run_tag}")
    logger.info(
        "Stage 2.7 CMA-ES | tau=%.2f seed=%d | gens=%d pop=%d R=%d | virt=%dx%d | device=%s",
        args.tau,
        args.seed,
        args.generations,
        args.popsize,
        args.rollouts_per_candidate,
        args.virtual_eval_starts,
        args.virtual_rollouts_per_start,
        device,
    )

    active_dims = load_active_dims(resolve_path(args.active_dims))
    splits = load_v1_v2_splits(
        splits_path=resolve_path(args.splits),
        latents_v1_dir=resolve_path(args.latents_v1),
        latents_r2_dir=resolve_path(args.latents_r2),
        active_dims=active_dims,
    )
    train_episodes = splits["train"]

    dynamics, dyn_ckpt = load_dynamics_model("lstm_mdn", resolve_path(args.ckpt), device=device)
    hidden_size = int(dyn_ckpt.get("hidden_size", 256))
    z_dim = int(dyn_ckpt.get("z_dim", len(active_dims)))

    vae = ConvVAE(z_dim=32).to(device)
    vae_ckpt = torch.load(resolve_path(args.vae), map_location=device)
    vae.load_state_dict(vae_ckpt["model_state_dict"])
    vae.eval()

    with open(resolve_path(args.calibrator), "r", encoding="utf-8") as f:
        cal_payload = json.load(f)
    calibrator = IsotonicCalibrator.from_dict(cal_payload)
    mean_tile_bonus = float(cal_payload.get("mean_tile_bonus", 3.4367))

    controller_proto = LinearController(z_dim=z_dim, hidden_size=hidden_size, action_dim=3)
    param_count = controller_proto.count_parameters()

    # 128 FIXED virtual start states (identical across ALL runs), repeated x2 = 256 rollouts
    virtual_rng = np.random.default_rng(12345)
    virtual_starts = sample_dream_starts(
        train_episodes,
        num_starts=args.virtual_eval_starts,
        context_steps=args.context_steps,
        rng=virtual_rng,
    )
    virtual_starts_expanded = [
        s for s in virtual_starts for _ in range(args.virtual_rollouts_per_start)
    ]

    real_monitor_seeds = [args.real_monitor_seed_base + i for i in range(args.real_monitor_episodes)]
    real_eval_seeds = [args.real_eval_seed_base + i for i in range(args.real_eval_episodes)]

    x0 = np.zeros(param_count, dtype=np.float64)
    es = cma.CMAEvolutionStrategy(
        x0,
        args.sigma0,
        {"popsize": args.popsize, "seed": args.seed, "verbose": -9, "verb_log": 0},
    )

    train_rng = np.random.default_rng(args.seed + 1000)
    history: list[dict[str, Any]] = []
    best_virtual_score = float("-inf")
    best_virtual_ci: Optional[dict[str, Any]] = None
    best_virtual_per_start: Optional[np.ndarray] = None
    best_virtual_details: Optional[dict[str, Any]] = None
    best_gen = 0
    best_params: Optional[np.ndarray] = None

    t_cma_start = time.perf_counter()
    total_eval_seconds = 0.0

    for gen in range(1, args.generations + 1):
        t_gen_start = time.perf_counter()
        solutions = es.ask()
        flat_pop = np.asarray(solutions, dtype=np.float32)

        gen_starts = sample_dream_starts(
            train_episodes,
            num_starts=args.rollouts_per_candidate,
            context_steps=args.context_steps,
            rng=train_rng,
        )
        pop_res = rollout_dream_population(
            model=dynamics,
            flat_pop=flat_pop,
            starts=gen_starts,
            context_steps=args.context_steps,
            horizon=args.horizon,
            tau=args.tau,
            calibrator=calibrator,
            mean_tile_bonus=mean_tile_bonus,
            rng=train_rng,
            device=device,
        )
        cand_scores = pop_res["returns"].mean(axis=1)
        es.tell(solutions, (-cand_scores).tolist())

        row: dict[str, Any] = {
            "gen": int(gen),
            "pop_mean": float(np.mean(cand_scores)),
            "pop_std": float(np.std(cand_scores)),
            "pop_best": float(np.max(cand_scores)),
            "virtual_score": None,
            "virtual_std": None,
            "virtual_ci95": None,
            "real_monitor_mean": None,
            "real_monitor_std": None,
            "real_monitor_tiles": None,
            "real_monitor_on_road": None,
            "real_monitor_speed": None,
            "real_monitor_distance": None,
        }

        do_virt = (gen == 1) or (gen % args.virtual_eval_every == 0) or (gen == args.generations)
        do_real = (gen == 1) or (gen % args.real_eval_every == 0) or (gen == args.generations)

        if do_virt or do_real:
            t_ev_start = time.perf_counter()
            xmean = np.asarray(es.result.xfavorite, dtype=np.float32)

            if do_virt:
                virt_res = rollout_dream_population(
                    model=dynamics,
                    flat_pop=xmean[np.newaxis, :],
                    starts=virtual_starts_expanded,
                    context_steps=args.context_steps,
                    horizon=args.horizon,
                    tau=args.tau,
                    calibrator=calibrator,
                    mean_tile_bonus=mean_tile_bonus,
                    rng=np.random.default_rng(77777),
                    device=device,
                    return_details=True,
                )
                per_start = (
                    virt_res["returns"][0]
                    .reshape(args.virtual_eval_starts, args.virtual_rollouts_per_start)
                    .mean(axis=1)
                )
                v_ci = bootstrap_mean_ci(per_start, seed=999)
                row["virtual_score"] = v_ci["mean"]
                row["virtual_std"] = v_ci["std"]
                row["virtual_ci95"] = [v_ci["ci95_low"], v_ci["ci95_high"]]

                if v_ci["mean"] > best_virtual_score:
                    best_virtual_score = v_ci["mean"]
                    best_virtual_ci = v_ci
                    best_virtual_per_start = per_start.copy()
                    best_virtual_details = virt_res["details"]
                    best_gen = gen
                    best_params = xmean.copy()

            if do_real:
                eval_ctrl = LinearController(
                    z_dim=z_dim, hidden_size=hidden_size, action_dim=3
                ).to(device)
                eval_ctrl.set_flat_params(xmean)
                real_mon = evaluate_controller_real(
                    controller=eval_ctrl,
                    vae=vae,
                    dynamics=dynamics,
                    active_dims=active_dims,
                    env_seeds=real_monitor_seeds,
                    device=device,
                )
                row["real_monitor_mean"] = real_mon["mean_reward"]
                row["real_monitor_std"] = real_mon["std_reward"]
                row["real_monitor_tiles"] = real_mon["mean_tiles"]
                row["real_monitor_on_road"] = real_mon["mean_on_road"]
                row["real_monitor_speed"] = real_mon["mean_forward_speed"]
                row["real_monitor_distance"] = real_mon["mean_distance_travelled"]

            total_eval_seconds += time.perf_counter() - t_ev_start

        row["wall_seconds"] = float(time.perf_counter() - t_gen_start)
        history.append(row)
        if do_virt or do_real:
            logger.info(
                "Gen %3d/%d | pop=%.2f/%.2f | virt=%s | real_mon=%s | %.2fs",
                gen,
                args.generations,
                row["pop_mean"],
                row["pop_best"],
                f"{row['virtual_score']:+.2f}" if row["virtual_score"] is not None else "-",
                f"{row['real_monitor_mean']:+.2f}" if row["real_monitor_mean"] is not None else "-",
                row["wall_seconds"],
            )

    cma_total_seconds = time.perf_counter() - t_cma_start
    assert best_params is not None and best_virtual_ci is not None and best_virtual_per_start is not None
    assert best_virtual_details is not None

    # Save best controller checkpoint
    final_controller = LinearController(
        z_dim=z_dim, hidden_size=hidden_size, action_dim=3
    ).to(device)
    final_controller.set_flat_params(best_params)
    ckpt_out = out_dir / "controller_best.pt"
    torch.save(
        {
            "state_dict": final_controller.state_dict(),
            "flat_params": best_params,
            "z_dim": z_dim,
            "hidden_size": hidden_size,
            "action_dim": 3,
            "param_count": param_count,
            "tau": float(args.tau),
            "cma_seed": int(args.seed),
            "selected_gen": int(best_gen),
            "best_virtual_score": float(best_virtual_score),
            "best_virtual_ci95": [best_virtual_ci["ci95_low"], best_virtual_ci["ci95_high"]],
        },
        ckpt_out,
    )

    t_final_start = time.perf_counter()

    # Paired dream reference policies on the exact same 128 x 2 virtual starts
    dream_ref_constant = evaluate_dream_fixed_action_or_policy(
        model=dynamics,
        starts=virtual_starts,
        context_steps=args.context_steps,
        horizon=args.horizon,
        tau=args.tau,
        calibrator=calibrator,
        mean_tile_bonus=mean_tile_bonus,
        policy_kind="constant",
        rng=np.random.default_rng(77777),
        device=device,
        rollouts_per_start=args.virtual_rollouts_per_start,
    )
    dream_ref_sr = evaluate_dream_fixed_action_or_policy(
        model=dynamics,
        starts=virtual_starts,
        context_steps=args.context_steps,
        horizon=args.horizon,
        tau=args.tau,
        calibrator=calibrator,
        mean_tile_bonus=mean_tile_bonus,
        policy_kind="smoothed_random",
        rng=np.random.default_rng(77777),
        device=device,
        rollouts_per_start=args.virtual_rollouts_per_start,
    )

    # Final 20-seed paired real evaluation (capturing first episode frames + t=50..60 start contexts)
    real_ctrl = evaluate_controller_real(
        controller=final_controller,
        vae=vae,
        dynamics=dynamics,
        active_dims=active_dims,
        env_seeds=real_eval_seeds,
        device=device,
        capture_first_frames=args.save_plots,
        capture_start_contexts=True,
    )
    captured_frames = real_ctrl.pop("captured_frames")
    captured_rewards = real_ctrl.pop("captured_rewards")
    captured_speeds = real_ctrl.pop("captured_speeds")
    start_contexts = real_ctrl.pop("start_contexts")

    # Paired same-start dream rollout from those exact 20 real t=60 states
    same_start_dream = evaluate_dream_on_real_start_contexts(
        model=dynamics,
        vae=vae,
        active_dims=active_dims,
        flat_params=best_params,
        start_contexts=start_contexts,
        horizon=args.horizon,
        tau=args.tau,
        calibrator=calibrator,
        mean_tile_bonus=mean_tile_bonus,
        device=device,
        rollouts_per_start=4,
    )

    # Load or compute shared 20-seed real reference policies
    refs_cache_path = resolve_path(args.real_refs_cache) if args.real_refs_cache else None
    if refs_cache_path is not None and refs_cache_path.exists():
        with open(refs_cache_path, "r", encoding="utf-8") as f:
            real_refs = json.load(f)
    else:
        real_refs = evaluate_reference_policies_real(
            vae=vae,
            dynamics=dynamics,
            active_dims=active_dims,
            env_seeds=real_eval_seeds,
            device=device,
        )
        if refs_cache_path is not None:
            ensure_dir(refs_cache_path.parent)
            with open(refs_cache_path, "w", encoding="utf-8") as f:
                json.dump(real_refs, f, indent=2)

    ctrl_ep_rew = np.asarray(real_ctrl["per_episode_rewards"], dtype=np.float64)
    const_ep_rew = np.asarray(real_refs["constant"]["per_episode_rewards"], dtype=np.float64)
    sr_ep_rew = np.asarray(real_refs["smoothed_random"]["per_episode_rewards"], dtype=np.float64)

    paired_vs_constant = bootstrap_mean_ci(ctrl_ep_rew - const_ep_rew, seed=1001)
    paired_vs_sr = bootstrap_mean_ci(ctrl_ep_rew - sr_ep_rew, seed=1002)

    # Optional per-run plots
    rollouts_r2_dir = resolve_path(args.rollouts_r2)
    if args.save_plots:
        save_real_episode_grid(
            frames=captured_frames,
            rewards=captured_rewards,
            speeds=captured_speeds,
            out_path=results_dir / f"ctrl_baseline_real_grid_{run_tag}.png",
            tau=args.tau,
            cma_seed=args.seed,
            real_seed=real_eval_seeds[0],
            start_t=60,
        )
        try:
            film_starts = pick_onroad_r2_starts(
                train_episodes, rollouts_r2_dir, context_steps=args.context_steps, num_starts=3, seed=42
            )
        except Exception:
            film_starts = virtual_starts[:3]
        film_res = rollout_dream_population(
            model=dynamics,
            flat_pop=best_params[np.newaxis, :],
            starts=film_starts,
            context_steps=args.context_steps,
            horizon=args.horizon,
            tau=args.tau,
            calibrator=calibrator,
            mean_tile_bonus=mean_tile_bonus,
            rng=np.random.default_rng(55555),
            device=device,
            return_trajectories=True,
        )
        save_filmstrip(
            vae=vae,
            trajectories=[film_res["trajectories"][i] for i in range(len(film_starts))],
            active_dims=active_dims,
            device=device,
            out_path=results_dir / f"ctrl_baseline_dream_filmstrip_{run_tag}.png",
            tau=args.tau,
        )

    final_eval_seconds = time.perf_counter() - t_final_start
    cma_pure_seconds = cma_total_seconds - total_eval_seconds

    virt_minus_real_gap = float(best_virtual_score - real_ctrl["mean_reward"])
    summary = {
        "config": {
            "tau": float(args.tau),
            "cma_seed": int(args.seed),
            "generations": int(args.generations),
            "popsize": int(args.popsize),
            "rollouts_per_candidate": int(args.rollouts_per_candidate),
            "horizon": int(args.horizon),
            "context_steps": int(args.context_steps),
            "sigma0": float(args.sigma0),
            "virtual_eval_every": int(args.virtual_eval_every),
            "real_eval_every": int(args.real_eval_every),
            "virtual_eval_starts": int(args.virtual_eval_starts),
            "virtual_rollouts_per_start": int(args.virtual_rollouts_per_start),
            "param_count": int(param_count),
            "device": str(device),
            "mean_tile_bonus": mean_tile_bonus,
            "ckpt": args.ckpt,
            "vae": args.vae,
            "calibrator": args.calibrator,
            "real_monitor_seeds": real_monitor_seeds,
            "real_eval_seeds": real_eval_seeds,
        },
        "timing": {
            "cma_loop_total_seconds": float(cma_total_seconds),
            "cma_rollout_only_seconds": float(cma_pure_seconds),
            "periodic_eval_seconds": float(total_eval_seconds),
            "final_eval_seconds": float(final_eval_seconds),
            "total_seconds": float(cma_total_seconds + final_eval_seconds),
            "mean_cma_rollout_gen_seconds": float(cma_pure_seconds / args.generations),
        },
        "selection": {
            "selected_by": "virtual_score",
            "selected_gen": int(best_gen),
            "best_virtual_score": float(best_virtual_score),
            "best_virtual_std": float(best_virtual_ci["std"]),
            "best_virtual_ci95": [best_virtual_ci["ci95_low"], best_virtual_ci["ci95_high"]],
            "per_start_virtual_scores": [float(v) for v in best_virtual_per_start],
            "dream_reward_decomposition": {
                k: v for k, v in best_virtual_details.items() if k != "expected_tiles_per_rollout"
            },
        },
        "virtual_minus_real_gap": virt_minus_real_gap,
        "paired_real_vs_constant": paired_vs_constant,
        "paired_real_vs_smoothed_random": paired_vs_sr,
        "same_start_dream_vs_real_20seeds": {
            "real_tiles_mean": real_ctrl["mean_tiles"],
            "dream_tiles_mean": same_start_dream["dream_mean_expected_tiles"],
            "real_reward_mean": real_ctrl["mean_reward"],
            "dream_reward_mean": same_start_dream["dream_mean_reward"],
            "dream_reward_std": same_start_dream["dream_std_reward"],
            "dream_decoded_on_road": same_start_dream["dream_decoded_on_road"],
            "real_action_abs_steer": real_ctrl["mean_abs_steer"],
            "real_action_gas": real_ctrl["mean_gas"],
            "real_action_brake": real_ctrl["mean_brake"],
            "dream_action_abs_steer": same_start_dream["dream_mean_abs_steer"],
            "dream_action_gas": same_start_dream["dream_mean_gas"],
            "dream_action_brake": same_start_dream["dream_mean_brake"],
            "per_start_dream_reward": same_start_dream["per_start_dream_reward"],
            "per_start_dream_tiles": same_start_dream["per_start_dream_tiles"],
        },
        "generation_history": history,
        "reference_policies_dream_128starts": {
            "final_controller": {
                "num_starts": int(args.virtual_eval_starts),
                "rollouts_per_start": int(args.virtual_rollouts_per_start),
                "mean_reward": float(best_virtual_score),
                "std_reward": float(best_virtual_ci["std"]),
                "ci95_low": best_virtual_ci["ci95_low"],
                "ci95_high": best_virtual_ci["ci95_high"],
                "mean_expected_tiles": best_virtual_details["dream_expected_tiles_mean"],
            },
            "constant": dream_ref_constant,
            "smoothed_random": dream_ref_sr,
        },
        "reference_policies_real_20seeds": {
            "final_controller": real_ctrl,
            **real_refs,
        },
        "artifacts": {
            "checkpoint": str(ckpt_out),
        },
    }

    json_path = results_dir / f"ctrl_baseline_{run_tag}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "DONE %s | gen=%d | virt=%.2f [%.2f, %.2f] | real=%.2f (tiles=%.1f, dist=%.1f, spd=%.1f, road=%.2f, %s) | gap=%+.2f | d_const=%+.2f | %.1fs",
        run_tag,
        best_gen,
        best_virtual_score,
        best_virtual_ci["ci95_low"],
        best_virtual_ci["ci95_high"],
        real_ctrl["mean_reward"],
        real_ctrl["mean_tiles"],
        real_ctrl["mean_distance_travelled"],
        real_ctrl["mean_forward_speed"],
        real_ctrl["mean_on_road"],
        real_ctrl["behavior_label"],
        virt_minus_real_gap,
        paired_vs_constant["mean"],
        summary["timing"]["total_seconds"],
    )


if __name__ == "__main__":
    main()
