"""Real CarRacing-v3 evaluation harness matching Stage 1/2 preprocessing and MDN-RNN state."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.collect_data import RoadFollowerPolicy, SmoothedRandomPolicy
from src.models.base import DynamicsModel
from src.models.controller import LinearController
from src.models.vae import ConvVAE
from src.preprocess import DEFAULT_PREPROCESS_CONFIG, preprocess_frames
from src.road_utils import compute_on_road_mask
from src.utils import make_car_racing_env

NEUTRAL_ACTION = np.array([0.0, 0.3, 0.0], dtype=np.float32)
LOW_SPEED_THRESHOLD = 5.0  # Box2D speed units/s (~10% of normal gas=0.3 cruise speed ~46 units/s)
CAR_RACING_DT = 1.0 / 50.0


def classify_real_behavior(
    mean_on_road: float,
    mean_speed: float,
    mean_low_speed_steps: float,
    eval_steps: int = 200,
) -> str:
    """Classify policy trajectory plainly as 'off-road', 'creeping/stationary', or 'driving'."""
    if mean_on_road < 0.5:
        return "off-road"
    if mean_speed < 10.0 or mean_low_speed_steps > 0.5 * eval_steps:
        return "creeping/stationary"
    return "driving"


def evaluate_policy_in_real_env(
    policy_fn: Callable[[np.ndarray, torch.Tensor, torch.Tensor, int], np.ndarray],
    vae: ConvVAE,
    dynamics: DynamicsModel,
    active_dims: list[int],
    env_seeds: list[int],
    device: torch.device,
    warmup_steps: int = 60,
    eval_steps: int = 200,
    context_steps: int = 10,
    capture_first_frames: bool = False,
    capture_start_contexts: bool = False,
    policy_reset_fn: Optional[Callable[[int], None]] = None,
) -> dict[str, Any]:
    """Run ``policy_fn(obs_96, z_t, h_t, t)`` on real CarRacing across paired ``env_seeds``.

    Steps ``0..warmup_steps-1`` feed ``NEUTRAL_ACTION`` while updating the VAE/LSTM
    state; ``policy_fn`` takes over at ``t = warmup_steps`` and is scored over
    ``[warmup_steps, warmup_steps + eval_steps)``.
    """
    vae.eval()
    dynamics.eval()  # type: ignore[attr-defined]
    total_steps = warmup_steps + eval_steps
    dims_t = torch.tensor(active_dims, dtype=torch.long, device=device)

    rewards_per_ep: list[float] = []
    tiles_per_ep: list[int] = []
    on_road_per_ep: list[float] = []
    mean_fwd_speed_per_ep: list[float] = []
    mean_speed_per_ep: list[float] = []
    low_speed_steps_per_ep: list[int] = []
    distance_per_ep: list[float] = []
    fwd_distance_per_ep: list[float] = []
    mean_abs_steer_per_ep: list[float] = []
    mean_gas_per_ep: list[float] = []
    mean_brake_per_ep: list[float] = []

    captured_frames: list[np.ndarray] = []
    captured_rewards: list[float] = []
    captured_speeds: list[float] = []
    start_contexts: list[dict[str, np.ndarray]] = []

    for ep_idx, seed in enumerate(env_seeds):
        if policy_reset_fn is not None:
            policy_reset_fn(seed)

        torch_gen = torch.Generator(device="cpu").manual_seed(seed + 50000)
        env, _ = make_car_racing_env(render_mode=None)
        fps = float(env.metadata.get("render_fps", 50) or 50)
        dt = 1.0 / fps

        ep_reward = 0.0
        ep_tiles = 0
        ep_on_road = 0
        ep_scored_steps = 0
        ep_fwd_speeds: list[float] = []
        ep_speeds: list[float] = []
        ep_low_speed_steps = 0
        ep_distance = 0.0
        ep_fwd_distance = 0.0
        ep_actions: list[np.ndarray] = []

        ctx_z: list[np.ndarray] = []
        ctx_a: list[np.ndarray] = []
        z_takeover: Optional[np.ndarray] = None

        try:
            obs, _ = env.reset(seed=seed)
            env.action_space.seed(seed)
            state = dynamics.init_state(batch_size=1, device=device)

            for t in range(total_steps):
                # Same preprocessing as training: crop 12 rows, resize 64x64, [0, 1]
                proc = preprocess_frames(obs, config=DEFAULT_PREPROCESS_CONFIG, skip_zoom=False)
                x = torch.from_numpy(proc).permute(2, 0, 1).unsqueeze(0).to(device)

                with torch.no_grad():
                    mu, logvar = vae.encode(x)
                    mu_act = mu[:, dims_t]
                    lv_act = logvar[:, dims_t]
                    eps = torch.randn(mu_act.shape, generator=torch_gen).to(device)
                    z_t = mu_act + torch.exp(0.5 * lv_act) * eps
                    h_t = state[0].squeeze(0) if isinstance(state, tuple) else state

                    if t < warmup_steps:
                        action = NEUTRAL_ACTION
                    else:
                        action = policy_fn(obs, z_t, h_t, t)

                    if capture_start_contexts:
                        if warmup_steps - context_steps <= t < warmup_steps:
                            ctx_z.append(z_t.squeeze(0).cpu().numpy())
                            ctx_a.append(action.astype(np.float32, copy=True))
                        elif t == warmup_steps:
                            z_takeover = z_t.squeeze(0).cpu().numpy()

                    a_t = torch.from_numpy(action.astype(np.float32, copy=False)).unsqueeze(0).to(
                        device
                    )
                    out = dynamics.step(z_t, a_t, state, tau=1.0)
                    state = out.state_next

                next_obs, rew, terminated, truncated, _ = env.step(action)
                rew_f = float(rew)

                if t >= warmup_steps:
                    ep_reward += rew_f
                    if rew_f > 0.0:
                        ep_tiles += 1
                    on_road_arr, _ = compute_on_road_mask(obs[np.newaxis, ...])
                    ep_on_road += int(on_road_arr[0])

                    car = getattr(env.unwrapped, "car", None)
                    if car is not None:
                        vx, vy = car.hull.linearVelocity
                        fx, fy = car.hull.GetWorldVector((0, 1))
                        speed_mag = float(math.hypot(vx, vy))
                        fwd_speed = float(vx * fx + vy * fy)
                    else:
                        speed_mag = 0.0
                        fwd_speed = 0.0

                    ep_speeds.append(speed_mag)
                    ep_fwd_speeds.append(fwd_speed)
                    if speed_mag < LOW_SPEED_THRESHOLD:
                        ep_low_speed_steps += 1
                    ep_distance += speed_mag * dt
                    ep_fwd_distance += fwd_speed * dt
                    ep_actions.append(action.astype(np.float32, copy=True))
                    ep_scored_steps += 1

                    if capture_first_frames and ep_idx == 0:
                        captured_frames.append(obs.copy())
                        captured_rewards.append(rew_f)
                        captured_speeds.append(fwd_speed)

                obs = next_obs
                if terminated or truncated:
                    break
        finally:
            env.close()

        rewards_per_ep.append(ep_reward)
        tiles_per_ep.append(ep_tiles)
        on_road_per_ep.append(ep_on_road / max(ep_scored_steps, 1))
        mean_fwd_speed_per_ep.append(float(np.mean(ep_fwd_speeds)) if ep_fwd_speeds else 0.0)
        mean_speed_per_ep.append(float(np.mean(ep_speeds)) if ep_speeds else 0.0)
        low_speed_steps_per_ep.append(ep_low_speed_steps)
        distance_per_ep.append(ep_distance)
        fwd_distance_per_ep.append(ep_fwd_distance)
        if ep_actions:
            acts_arr = np.stack(ep_actions, axis=0)
            mean_abs_steer_per_ep.append(float(np.mean(np.abs(acts_arr[:, 0]))))
            mean_gas_per_ep.append(float(np.mean(acts_arr[:, 1])))
            mean_brake_per_ep.append(float(np.mean(acts_arr[:, 2])))
        else:
            mean_abs_steer_per_ep.append(0.0)
            mean_gas_per_ep.append(0.0)
            mean_brake_per_ep.append(0.0)

        if capture_start_contexts and z_takeover is not None and len(ctx_z) == context_steps:
            start_contexts.append(
                {
                    "seed": np.array(seed, dtype=np.int64),
                    "z_ctx": np.stack(ctx_z, axis=0),
                    "a_ctx": np.stack(ctx_a, axis=0),
                    "z0": z_takeover,
                }
            )

    mean_road = float(np.mean(on_road_per_ep))
    mean_sp = float(np.mean(mean_speed_per_ep))
    mean_low_steps = float(np.mean(low_speed_steps_per_ep))

    return {
        "num_episodes": len(env_seeds),
        "low_speed_threshold": LOW_SPEED_THRESHOLD,
        "dt_seconds": CAR_RACING_DT,
        "mean_reward": float(np.mean(rewards_per_ep)),
        "std_reward": float(np.std(rewards_per_ep)),
        "mean_tiles": float(np.mean(tiles_per_ep)),
        "std_tiles": float(np.std(tiles_per_ep)),
        "mean_on_road": mean_road,
        "std_on_road": float(np.std(on_road_per_ep)),
        "mean_forward_speed": float(np.mean(mean_fwd_speed_per_ep)),
        "std_forward_speed": float(np.std(mean_fwd_speed_per_ep)),
        "mean_speed": mean_sp,
        "std_speed": float(np.std(mean_speed_per_ep)),
        "mean_low_speed_steps": mean_low_steps,
        "std_low_speed_steps": float(np.std(low_speed_steps_per_ep)),
        "mean_distance_travelled": float(np.mean(distance_per_ep)),
        "std_distance_travelled": float(np.std(distance_per_ep)),
        "mean_forward_distance": float(np.mean(fwd_distance_per_ep)),
        "std_forward_distance": float(np.std(fwd_distance_per_ep)),
        "mean_abs_steer": float(np.mean(mean_abs_steer_per_ep)),
        "mean_gas": float(np.mean(mean_gas_per_ep)),
        "mean_brake": float(np.mean(mean_brake_per_ep)),
        "behavior_label": classify_real_behavior(
            mean_on_road=mean_road,
            mean_speed=mean_sp,
            mean_low_speed_steps=mean_low_steps,
            eval_steps=eval_steps,
        ),
        "per_episode_rewards": rewards_per_ep,
        "per_episode_tiles": tiles_per_ep,
        "per_episode_on_road": on_road_per_ep,
        "per_episode_forward_speed": mean_fwd_speed_per_ep,
        "per_episode_low_speed_steps": low_speed_steps_per_ep,
        "per_episode_distance": distance_per_ep,
        "captured_frames": captured_frames,
        "captured_rewards": captured_rewards,
        "captured_speeds": captured_speeds,
        "start_contexts": start_contexts,
    }


def evaluate_controller_real(
    controller: LinearController,
    vae: ConvVAE,
    dynamics: DynamicsModel,
    active_dims: list[int],
    env_seeds: list[int],
    device: torch.device,
    capture_first_frames: bool = False,
    capture_start_contexts: bool = False,
) -> dict[str, Any]:
    """Evaluate a trained ``LinearController`` in real CarRacing."""
    controller.eval()

    def policy_fn(_obs: np.ndarray, z_t: torch.Tensor, h_t: torch.Tensor, _t: int) -> np.ndarray:
        with torch.no_grad():
            return controller(z_t, h_t).squeeze(0).cpu().numpy().astype(np.float32)

    return evaluate_policy_in_real_env(
        policy_fn=policy_fn,
        vae=vae,
        dynamics=dynamics,
        active_dims=active_dims,
        env_seeds=env_seeds,
        device=device,
        capture_first_frames=capture_first_frames,
        capture_start_contexts=capture_start_contexts,
    )


def evaluate_reference_policies_real(
    vae: ConvVAE,
    dynamics: DynamicsModel,
    active_dims: list[int],
    env_seeds: list[int],
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """Evaluate constant, smoothed_random, and road_follower on paired real seeds."""
    # 1. Constant policy (steer=0, gas=0.3, brake=0)
    const_res = evaluate_policy_in_real_env(
        policy_fn=lambda _o, _z, _h, _t: NEUTRAL_ACTION,
        vae=vae,
        dynamics=dynamics,
        active_dims=active_dims,
        env_seeds=env_seeds,
        device=device,
    )

    # 2. Smoothed-random policy
    holder_sr: dict[str, Any] = {}

    def reset_sr(seed: int) -> None:
        holder_sr["p"] = SmoothedRandomPolicy(np.random.default_rng(seed + 70000))

    sr_res = evaluate_policy_in_real_env(
        policy_fn=lambda obs, _z, _h, _t: holder_sr["p"].sample_action(obs),
        vae=vae,
        dynamics=dynamics,
        active_dims=active_dims,
        env_seeds=env_seeds,
        device=device,
        policy_reset_fn=reset_sr,
    )

    # 3. Pixel-based road follower
    holder_rf: dict[str, Any] = {}

    def reset_rf(seed: int) -> None:
        holder_rf["p"] = RoadFollowerPolicy(np.random.default_rng(seed + 80000), with_kicks=False)

    rf_res = evaluate_policy_in_real_env(
        policy_fn=lambda obs, _z, _h, _t: holder_rf["p"].sample_action(obs),
        vae=vae,
        dynamics=dynamics,
        active_dims=active_dims,
        env_seeds=env_seeds,
        device=device,
        policy_reset_fn=reset_rf,
    )

    for res in (const_res, sr_res, rf_res):
        res.pop("captured_frames", None)
        res.pop("captured_rewards", None)
        res.pop("captured_speeds", None)
        res.pop("start_contexts", None)

    return {
        "constant": const_res,
        "smoothed_random": sr_res,
        "road_follower": rf_res,
    }


def compute_recorded_r2_window_stats(
    rollouts_r2_dir: Path, start_t: int = 60, end_t: int = 260
) -> dict[str, dict[str, float]]:
    """Compute per-mode return, tiles, and on-road fraction on recorded Round-2 [60, 260)."""
    with open(rollouts_r2_dir / "manifest.json", "r", encoding="utf-8") as f:
        ep_modes: dict[str, str] = json.load(f)["episodes"]

    by_mode: dict[str, dict[str, list[float]]] = {}
    for fname, mode in sorted(ep_modes.items()):
        with np.load(rollouts_r2_dir / fname) as d:
            obs = d["obs"][start_t:end_t]
            rewards = d["rewards"][start_t:end_t]
        if len(rewards) == 0:
            continue
        on_road, _ = compute_on_road_mask(obs)
        bucket = by_mode.setdefault(mode, {"rew": [], "tiles": [], "road": []})
        bucket["rew"].append(float(np.sum(rewards)))
        bucket["tiles"].append(float(np.sum(rewards > 0.0)))
        bucket["road"].append(float(np.mean(on_road)))

    return {
        mode: {
            "count": len(vals["rew"]),
            "mean_reward": float(np.mean(vals["rew"])),
            "std_reward": float(np.std(vals["rew"])),
            "mean_tiles": float(np.mean(vals["tiles"])),
            "std_tiles": float(np.std(vals["tiles"])),
            "mean_on_road": float(np.mean(vals["road"])),
        }
        for mode, vals in sorted(by_mode.items())
    }
