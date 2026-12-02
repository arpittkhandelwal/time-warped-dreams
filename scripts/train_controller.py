"""Stage 2.7 / 5: Train a linear world-model controller inside DreamEnv via CMA-ES.

Optimizes a single-layer linear controller ``a = squash(W [z_t, h_t] + b)`` entirely
inside the learned world model (no real-environment gradients or reward queries during
CMA-ES updates) and evaluates the selected controller and reference policies in real
``CarRacing-v3`` episodes.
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
from src.dream_env import pick_onroad_r2_starts, save_filmstrip
from src.models.base import DynamicsModel
from src.models.controller import LinearController
from src.models.vae import ConvVAE, resolve_device
from src.real_eval import (
    compute_recorded_r2_window_stats,
    evaluate_controller_real,
    evaluate_reference_policies_real,
)
from src.utils import ensure_dir, resolve_path, set_seed, setup_logger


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
            s.unsqueeze(1).expand(s.shape[0], num_candidates, s.shape[1], s.shape[2]).reshape(
                s.shape[0], num_candidates * s.shape[1], s.shape[2]
            ).contiguous()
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
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Run vectorized ``(P * R)`` 200-step dream rollouts with no early termination.

    Args:
        flat_pop: Candidate controller parameters of shape ``(P, 807)``.
        starts: ``R`` start windows shared across all ``P`` candidates.

    Returns:
        returns: Cumulative ``expected_tile`` rewards of shape ``(P, R)``.
        trajectories: Optional active latent trajectories ``(R, horizon + 1, D)`` when ``P == 1``.
    """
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

    z = z0_r.unsqueeze(0).expand(pop_size, num_starts, z_dim).reshape(batch_total, z_dim).contiguous()
    state = _expand_state(state0_r, pop_size)

    tile_probs_steps = torch.empty((horizon, batch_total), dtype=torch.float32, device=device)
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
            z = out.z_next
            state = out.state_next
            if traj_list is not None:
                traj_list.append(z[:num_starts].detach().cpu().numpy())

    tile_probs_np = tile_probs_steps.cpu().numpy().reshape(horizon, pop_size, num_starts)
    cal_probs = calibrator.predict(tile_probs_np)
    step_rewards = cal_probs * mean_tile_bonus - 0.1
    returns = step_rewards.sum(axis=0).astype(np.float64)  # (P, R)

    if traj_list is not None:
        trajectories = np.stack(traj_list, axis=1)  # (R, horizon + 1, D)
        return returns, trajectories
    return returns, None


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
) -> dict[str, float]:
    """Evaluate ``constant`` or ``smoothed_random`` in dream on fixed starts."""
    num_starts = len(starts)
    z, state = warmup_starts_batch(
        model=model,
        starts=starts,
        context_steps=context_steps,
        tau=tau,
        rng=rng,
        device=device,
    )

    if policy_kind == "smoothed_random":
        sr_policies = [
            SmoothedRandomPolicy(np.random.default_rng(int(rng.integers(0, 2**31 - 1))))
            for _ in range(num_starts)
        ]
    elif policy_kind == "constant":
        const_action = torch.tensor([0.0, 0.3, 0.0], dtype=torch.float32, device=device).expand(
            num_starts, 3
        )
    else:
        raise ValueError(f"Unsupported dream reference policy: {policy_kind}")

    tile_probs_steps = torch.empty((horizon, num_starts), dtype=torch.float32, device=device)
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
    returns = (cal_probs * mean_tile_bonus - 0.1).sum(axis=0)
    return {
        "num_starts": int(num_starts),
        "mean_reward": float(np.mean(returns)),
        "std_reward": float(np.std(returns)),
    }


def save_training_curves(
    history: list[dict[str, Any]],
    out_path: Path,
    tau: float,
    selected_gen: int,
) -> None:
    """Plot CMA-ES pop returns, 32-start virtual score, and 8-ep real monitor score."""
    gens = [h["gen"] for h in history]
    pop_mean = [h["pop_mean"] for h in history]
    pop_best = [h["pop_best"] for h in history]

    eval_rows = [h for h in history if h.get("virtual_score") is not None]
    eval_gens = [h["gen"] for h in eval_rows]
    virt_mean = [h["virtual_score"] for h in eval_rows]
    virt_std = [h["virtual_std"] for h in eval_rows]
    real_mean = [h["real_monitor_mean"] for h in eval_rows]
    real_std = [h["real_monitor_std"] for h in eval_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    ax1.plot(gens, pop_mean, label="Pop mean (4 dream starts)", color="#4c72b0", alpha=0.8)
    ax1.plot(gens, pop_best, label="Pop best (4 dream starts)", color="#55a868", linestyle="--")
    if eval_gens:
        ax1.errorbar(
            eval_gens,
            virt_mean,
            yerr=virt_std,
            label="Virtual score (32 fixed starts)",
            color="#c44e52",
            marker="o",
            capsize=3,
        )
    ax1.axvline(selected_gen, color="black", linestyle=":", label=f"Selected gen {selected_gen}")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Dream 200-step return")
    ax1.set_title(f"Dream Optimization (tau={tau:.1f})")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    if eval_gens:
        ax2.errorbar(
            eval_gens,
            real_mean,
            yerr=real_std,
            label="Real CarRacing (8 monitor seeds)",
            color="#8172b3",
            marker="s",
            capsize=3,
        )
    ax2.axvline(selected_gen, color="black", linestyle=":", label=f"Selected gen {selected_gen}")
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Real 200-step return (t=60..259)")
    ax2.set_title(f"Real-Env Monitoring Only (tau={tau:.1f})")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_real_episode_grid(
    frames: list[np.ndarray],
    rewards: list[float],
    out_path: Path,
    tau: float,
    real_seed: int,
    start_t: int = 60,
) -> None:
    """Save a 4x4 grid of 16 evenly spaced frames from a real controller rollout."""
    if len(frames) < 16:
        raise ValueError(f"Expected >= 16 captured frames, got {len(frames)}")
    indices = np.linspace(0, len(frames) - 1, num=16, dtype=int)
    cum_rewards = np.cumsum(rewards)

    fig, axes = plt.subplots(4, 4, figsize=(10.5, 10.8))
    for plot_idx, frame_idx in enumerate(indices):
        r = plot_idx // 4
        c = plot_idx % 4
        ax = axes[r, c]
        ax.imshow(frames[frame_idx])
        ax.set_title(
            f"t={start_t + int(frame_idx)} | R={cum_rewards[frame_idx]:+.1f}",
            fontsize=8.5,
        )
        ax.axis("off")

    fig.suptitle(
        f"Real CarRacing Episode (seed={real_seed}, controller tau={tau:.1f}, total R={cum_rewards[-1]:+.1f})",
        fontsize=11.5,
    )
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a linear controller in DreamEnv via CMA-ES.")
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--popsize", type=int, default=32)
    parser.add_argument("--rollouts-per-candidate", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--context-steps", type=int, default=10)
    parser.add_argument("--sigma0", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--virtual-eval-starts", type=int, default=32)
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    tau_tag = f"tau{args.tau:g}"
    out_dir = resolve_path(args.out) / tau_tag
    results_dir = resolve_path(args.results_dir)
    ensure_dir(out_dir)
    ensure_dir(results_dir)

    logger = setup_logger(f"train_controller_{tau_tag}")
    logger.info(
        "Starting Stage 2.7 controller training | tau=%.2f | gens=%d | pop=%d | R=%d | device=%s",
        args.tau,
        args.generations,
        args.popsize,
        args.rollouts_per_candidate,
        device,
    )

    # Load models & data
    active_dims = load_active_dims(resolve_path(args.active_dims))
    splits = load_v1_v2_splits(
        splits_path=resolve_path(args.splits),
        latents_v1_dir=resolve_path(args.latents_v1),
        latents_r2_dir=resolve_path(args.latents_r2),
        active_dims=active_dims,
    )
    train_episodes = splits["train"]

    dynamics, dyn_ckpt = load_dynamics_model(
        "lstm_mdn", resolve_path(args.ckpt), device=device
    )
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
    logger.info("LinearController parameter count: %d (expected 807)", param_count)

    # Fixed evaluation sets
    virtual_rng = np.random.default_rng(12345)
    virtual_starts = sample_dream_starts(
        train_episodes,
        num_starts=args.virtual_eval_starts,
        context_steps=args.context_steps,
        rng=virtual_rng,
    )
    real_monitor_seeds = [args.real_monitor_seed_base + i for i in range(args.real_monitor_episodes)]
    real_eval_seeds = [args.real_eval_seed_base + i for i in range(args.real_eval_episodes)]

    # Initialize CMA-ES
    x0 = np.zeros(param_count, dtype=np.float64)
    es = cma.CMAEvolutionStrategy(
        x0,
        args.sigma0,
        {
            "popsize": args.popsize,
            "seed": args.seed,
            "verbose": -9,
            "verb_log": 0,
        },
    )

    train_rng = np.random.default_rng(args.seed + 100)
    history: list[dict[str, Any]] = []
    best_virtual_score = float("-inf")
    best_virtual_std = 0.0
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
        returns_pr, _ = rollout_dream_population(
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
        cand_scores = returns_pr.mean(axis=1)
        es.tell(solutions, (-cand_scores).tolist())

        row: dict[str, Any] = {
            "gen": int(gen),
            "pop_mean": float(np.mean(cand_scores)),
            "pop_std": float(np.std(cand_scores)),
            "pop_best": float(np.max(cand_scores)),
            "virtual_score": None,
            "virtual_std": None,
            "real_monitor_mean": None,
            "real_monitor_std": None,
            "real_monitor_tiles": None,
            "real_monitor_on_road": None,
        }

        should_eval = gen == 1 or (gen % args.eval_every == 0) or (gen == args.generations)
        if should_eval:
            t_ev_start = time.perf_counter()
            xmean = np.asarray(es.result.xfavorite, dtype=np.float32)

            virt_rng_eval = np.random.default_rng(77777)
            virt_ret, _ = rollout_dream_population(
                model=dynamics,
                flat_pop=xmean[np.newaxis, :],
                starts=virtual_starts,
                context_steps=args.context_steps,
                horizon=args.horizon,
                tau=args.tau,
                calibrator=calibrator,
                mean_tile_bonus=mean_tile_bonus,
                rng=virt_rng_eval,
                device=device,
            )
            v_mean = float(np.mean(virt_ret[0]))
            v_std = float(np.std(virt_ret[0]))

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

            row["virtual_score"] = v_mean
            row["virtual_std"] = v_std
            row["real_monitor_mean"] = real_mon["mean_reward"]
            row["real_monitor_std"] = real_mon["std_reward"]
            row["real_monitor_tiles"] = real_mon["mean_tiles"]
            row["real_monitor_on_road"] = real_mon["mean_on_road"]

            # Selection strictly by virtual score (dream only; real monitor never used)
            if v_mean > best_virtual_score:
                best_virtual_score = v_mean
                best_virtual_std = v_std
                best_gen = gen
                best_params = xmean.copy()

            total_eval_seconds += time.perf_counter() - t_ev_start

        row["wall_seconds"] = float(time.perf_counter() - t_gen_start)
        history.append(row)
        logger.info(
            "Gen %3d/%d | pop_mean=%+.2f pop_best=%+.2f | virt=%s | real_mon=%s | %.2fs",
            gen,
            args.generations,
            row["pop_mean"],
            row["pop_best"],
            f"{row['virtual_score']:+.2f}" if row["virtual_score"] is not None else "-",
            f"{row['real_monitor_mean']:+.2f}" if row["real_monitor_mean"] is not None else "-",
            row["wall_seconds"],
        )

    cma_total_seconds = time.perf_counter() - t_cma_start
    assert best_params is not None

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
            "selected_gen": best_gen,
            "best_virtual_score": best_virtual_score,
            "best_virtual_std": best_virtual_std,
            "seed": args.seed,
        },
        ckpt_out,
    )
    logger.info("Saved selected controller (gen=%d, virtual=%.2f) to %s", best_gen, best_virtual_score, ckpt_out)

    # Final Dream + Real evaluations (controller + reference policies)
    t_final_start = time.perf_counter()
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
    )

    # 3-dream filmstrip on on-road r2 starts (falling back to first 3 virtual starts if unavailable)
    rollouts_r2_dir = resolve_path(args.rollouts_r2)
    try:
        filmstrip_starts = pick_onroad_r2_starts(
            train_episodes, rollouts_r2_dir, context_steps=args.context_steps, num_starts=3, seed=42
        )
    except Exception:
        filmstrip_starts = virtual_starts[:3]

    _, filmstrip_trajs = rollout_dream_population(
        model=dynamics,
        flat_pop=best_params[np.newaxis, :],
        starts=filmstrip_starts,
        context_steps=args.context_steps,
        horizon=args.horizon,
        tau=args.tau,
        calibrator=calibrator,
        mean_tile_bonus=mean_tile_bonus,
        rng=np.random.default_rng(55555),
        device=device,
        return_trajectories=True,
    )
    assert filmstrip_trajs is not None
    filmstrip_path = results_dir / f"ctrl_baseline_{tau_tag}_dream_filmstrip.png"
    save_filmstrip(
        vae=vae,
        trajectories=[filmstrip_trajs[i] for i in range(len(filmstrip_starts))],
        active_dims=active_dims,
        device=device,
        out_path=filmstrip_path,
        tau=args.tau,
    )

    # Real 20-seed paired evaluation
    logger.info("Evaluating final controller on %d paired real CarRacing seeds...", len(real_eval_seeds))
    real_ctrl = evaluate_controller_real(
        controller=final_controller,
        vae=vae,
        dynamics=dynamics,
        active_dims=active_dims,
        env_seeds=real_eval_seeds,
        device=device,
        capture_first_frames=True,
    )
    captured_frames = real_ctrl.pop("captured_frames")
    captured_rewards = real_ctrl.pop("captured_rewards")

    real_grid_path = results_dir / f"ctrl_baseline_{tau_tag}_real_grid.png"
    save_real_episode_grid(
        frames=captured_frames,
        rewards=captured_rewards,
        out_path=real_grid_path,
        tau=args.tau,
        real_seed=real_eval_seeds[0],
        start_t=60,
    )

    logger.info("Evaluating reference policies on %d paired real seeds...", len(real_eval_seeds))
    real_refs = evaluate_reference_policies_real(
        vae=vae,
        dynamics=dynamics,
        active_dims=active_dims,
        env_seeds=real_eval_seeds,
        device=device,
    )
    recorded_r2_stats = compute_recorded_r2_window_stats(rollouts_r2_dir, start_t=60, end_t=260)
    final_eval_seconds = time.perf_counter() - t_final_start

    curves_path = results_dir / f"ctrl_baseline_{tau_tag}_curves.png"
    save_training_curves(history, curves_path, tau=args.tau, selected_gen=best_gen)

    cma_pure_seconds = cma_total_seconds - total_eval_seconds
    summary = {
        "config": {
            "tau": float(args.tau),
            "generations": int(args.generations),
            "popsize": int(args.popsize),
            "rollouts_per_candidate": int(args.rollouts_per_candidate),
            "horizon": int(args.horizon),
            "context_steps": int(args.context_steps),
            "sigma0": float(args.sigma0),
            "eval_every": int(args.eval_every),
            "param_count": int(param_count),
            "seed": int(args.seed),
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
            "best_virtual_std": float(best_virtual_std),
        },
        "generation_history": history,
        "reference_policies_dream_32starts": {
            "final_controller": {
                "num_starts": int(args.virtual_eval_starts),
                "mean_reward": float(best_virtual_score),
                "std_reward": float(best_virtual_std),
            },
            "constant": dream_ref_constant,
            "smoothed_random": dream_ref_sr,
        },
        "reference_policies_real_20seeds": {
            "final_controller": real_ctrl,
            **real_refs,
        },
        "recorded_r2_t60_260": recorded_r2_stats,
        "artifacts": {
            "checkpoint": str(ckpt_out),
            "curves_png": str(curves_path),
            "dream_filmstrip_png": str(filmstrip_path),
            "real_grid_png": str(real_grid_path),
        },
    }

    json_path = results_dir / f"ctrl_baseline_{tau_tag}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved summary JSON to %s", json_path)
    logger.info(
        "FINAL REAL (20 seeds) | controller=%.2f+-%.2f (tiles=%.1f, road=%.2f) | const=%.2f | sr=%.2f | follower=%.2f",
        real_ctrl["mean_reward"],
        real_ctrl["std_reward"],
        real_ctrl["mean_tiles"],
        real_ctrl["mean_on_road"],
        real_refs["constant"]["mean_reward"],
        real_refs["smoothed_random"]["mean_reward"],
        real_refs["road_follower"]["mean_reward"],
    )


if __name__ == "__main__":
    main()
