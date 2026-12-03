"""Run and aggregate the full Stage 2.7 CMA-ES baseline suite (4 taus x 3 CMA seeds)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_dynamics import load_dynamics_model
from scripts.train_controller import (
    bootstrap_mean_ci,
    rollout_dream_population,
    sample_dream_starts,
    save_real_episode_grid,
)
from src.calibration import IsotonicCalibrator
from src.data.latent_seq import load_active_dims, load_v1_v2_splits
from src.dream_env import pick_onroad_r2_starts, save_filmstrip
from src.models.controller import LinearController
from src.models.vae import ConvVAE, resolve_device
from src.real_eval import compute_recorded_r2_window_stats, evaluate_controller_real
from src.utils import ensure_dir, resolve_path, setup_logger

DEFAULT_TAUS = (0.1, 0.5, 1.0, 1.2)
DEFAULT_SEEDS = (0, 1, 2)


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}


def plot_curves_per_tau(
    by_tau: dict[str, list[dict[str, Any]]],
    out_path: Path,
) -> None:
    """Plot virtual score and real monitoring score vs generation (mean +- std over seeds)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), sharex=True)
    tau_keys = sorted(by_tau.keys(), key=lambda s: float(s))

    for ax, tau_str in zip(axes.ravel(), tau_keys):
        runs = by_tau[tau_str]
        # Align evaluated generations across seeds
        virt_gens = [
            row["gen"] for row in runs[0]["generation_history"] if row["virtual_score"] is not None
        ]
        real_gens = [
            row["gen"]
            for row in runs[0]["generation_history"]
            if row["real_monitor_mean"] is not None
        ]

        virt_mat = np.array(
            [
                [
                    row["virtual_score"]
                    for row in r["generation_history"]
                    if row["virtual_score"] is not None
                ]
                for r in runs
            ],
            dtype=np.float64,
        )
        real_mat = np.array(
            [
                [
                    row["real_monitor_mean"]
                    for row in r["generation_history"]
                    if row["real_monitor_mean"] is not None
                ]
                for r in runs
            ],
            dtype=np.float64,
        )

        v_mean, v_std = virt_mat.mean(axis=0), virt_mat.std(axis=0)
        r_mean, r_std = real_mat.mean(axis=0), real_mat.std(axis=0)

        ax.plot(
            virt_gens,
            v_mean,
            color="#c44e52",
            marker="o",
            markersize=3.5,
            label="Virtual score (128x2 dream)",
        )
        ax.fill_between(virt_gens, v_mean - v_std, v_mean + v_std, color="#c44e52", alpha=0.18)

        ax.plot(
            real_gens,
            r_mean,
            color="#4c72b0",
            marker="s",
            markersize=4.0,
            label="Real monitor (8 env seeds)",
        )
        ax.fill_between(real_gens, r_mean - r_std, r_mean + r_std, color="#4c72b0", alpha=0.18)

        const_real = runs[0]["reference_policies_real_20seeds"]["constant"]["mean_reward"]
        ax.axhline(
            const_real,
            color="#55a868",
            linestyle="--",
            linewidth=1.2,
            label=f"Real constant ({const_real:.1f})",
        )
        ax.set_title(f"tau = {tau_str} (mean ± std over {len(runs)} CMA seeds)")
        ax.set_xlabel("CMA-ES Generation")
        ax.set_ylabel("200-step Return")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle(
        "Stage 2.7 Controller Training: Virtual Score vs Real Monitoring Across Temperatures",
        fontsize=13,
    )
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_best_seed_visuals(
    best_runs: dict[str, dict[str, Any]],
    results_dir: Path,
    device: torch.device,
) -> dict[str, dict[str, str]]:
    """Save 16-frame real grid + 3x8 dream filmstrip for best CMA seed of each tau."""
    active_dims = load_active_dims(resolve_path("data/active_dims.json"))
    splits = load_v1_v2_splits(
        splits_path=resolve_path("data/splits_v2.json"),
        latents_v1_dir=resolve_path("data/latents"),
        latents_r2_dir=resolve_path("data/latents_r2"),
        active_dims=active_dims,
    )
    train_episodes = splits["train"]
    dynamics, _ = load_dynamics_model(
        "lstm_mdn", resolve_path("checkpoints/mdn_rnn_v2/seed43/mdn_rnn_best.pt"), device=device
    )
    vae = ConvVAE(z_dim=32).to(device)
    vae_ckpt = torch.load(resolve_path("checkpoints/vae/vae_best.pt"), map_location=device)
    vae.load_state_dict(vae_ckpt["model_state_dict"])
    vae.eval()

    with open(resolve_path("checkpoints/mdn_rnn_v2/tile_calibrator_r2.json"), "r", encoding="utf-8") as f:
        cal_payload = json.load(f)
    calibrator = IsotonicCalibrator.from_dict(cal_payload)
    mean_tile_bonus = float(cal_payload.get("mean_tile_bonus", 3.4367))

    try:
        film_starts = pick_onroad_r2_starts(
            train_episodes, resolve_path("data/rollouts_r2"), context_steps=10, num_starts=3, seed=42
        )
    except Exception:
        film_starts = sample_dream_starts(
            train_episodes, num_starts=3, context_steps=10, rng=np.random.default_rng(12345)
        )

    out_paths: dict[str, dict[str, str]] = {}
    for tau_str, run_json in sorted(best_runs.items(), key=lambda kv: float(kv[0])):
        tau = float(tau_str)
        cma_seed = int(run_json["config"]["cma_seed"])
        ckpt_path = Path(run_json["artifacts"]["checkpoint"])
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

        ctrl = LinearController(
            z_dim=int(ckpt["z_dim"]),
            hidden_size=int(ckpt["hidden_size"]),
            action_dim=int(ckpt["action_dim"]),
        ).to(device)
        ctrl.set_flat_params(ckpt["flat_params"])

        real_seeds = [int(s) for s in run_json["config"]["real_eval_seeds"]]
        # Only need episode 0 frames cleanly, fast (<1.5s)
        res_ep0 = evaluate_controller_real(
            controller=ctrl,
            vae=vae,
            dynamics=dynamics,
            active_dims=active_dims,
            env_seeds=real_seeds[:1],
            device=device,
            capture_first_frames=True,
        )
        grid_path = results_dir / f"ctrl_baseline_real_grid_tau{tau:g}.png"
        save_real_episode_grid(
            frames=res_ep0["captured_frames"],
            rewards=res_ep0["captured_rewards"],
            speeds=res_ep0["captured_speeds"],
            out_path=grid_path,
            tau=tau,
            cma_seed=cma_seed,
            real_seed=real_seeds[0],
            start_t=60,
        )

        film_res = rollout_dream_population(
            model=dynamics,
            flat_pop=ckpt["flat_params"][np.newaxis, :],
            starts=film_starts,
            context_steps=10,
            horizon=200,
            tau=tau,
            calibrator=calibrator,
            mean_tile_bonus=mean_tile_bonus,
            rng=np.random.default_rng(55555),
            device=device,
            return_trajectories=True,
        )
        film_path = results_dir / f"ctrl_baseline_dream_filmstrip_tau{tau:g}.png"
        save_filmstrip(
            vae=vae,
            trajectories=[film_res["trajectories"][i] for i in range(len(film_starts))],
            active_dims=active_dims,
            device=device,
            out_path=film_path,
            tau=tau,
        )
        out_paths[tau_str] = {
            "best_seed": str(cma_seed),
            "real_grid_png": str(grid_path),
            "dream_filmstrip_png": str(film_path),
        }
    return out_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full Stage 2.7 CMA-ES baseline suite.")
    parser.add_argument("--taus", type=float, nargs="+", default=list(DEFAULT_TAUS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--out", type=str, default="checkpoints/ctrl_baseline")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logger("ctrl_suite")
    results_dir = resolve_path(args.results_dir)
    ensure_dir(results_dir)
    device = resolve_device(args.device)

    for tau in args.taus:
        for seed in args.seeds:
            run_json_path = results_dir / f"ctrl_baseline_tau{tau:g}_seed{seed}.json"
            if args.resume and run_json_path.exists():
                logger.info("Skipping existing %s (--resume)", run_json_path.name)
                continue
            cmd = [
                sys.executable,
                "-u",
                str(resolve_path("scripts/train_controller.py")),
                "--tau",
                f"{tau:g}",
                "--seed",
                str(seed),
                "--out",
                args.out,
                "--results-dir",
                args.results_dir,
            ]
            if args.device is not None:
                cmd.extend(["--device", args.device])
            logger.info("Launching: %s", " ".join(cmd))
            subprocess.run(cmd, check=True)

    # Aggregate results across seeds per tau
    by_tau: dict[str, list[dict[str, Any]]] = {}
    for tau in args.taus:
        tau_key = f"{tau:g}"
        by_tau[tau_key] = []
        for seed in args.seeds:
            p = results_dir / f"ctrl_baseline_tau{tau:g}_seed{seed}.json"
            with open(p, "r", encoding="utf-8") as f:
                by_tau[tau_key].append(json.load(f))

    tau_summaries: dict[str, Any] = {}
    best_runs: dict[str, dict[str, Any]] = {}

    for tau_key, runs in by_tau.items():
        best_run = max(runs, key=lambda r: r["selection"]["best_virtual_score"])
        best_runs[tau_key] = best_run

        # Seed-averaged per-episode rewards on the 20 paired real seeds & 128 virtual starts
        mean_real_ep_mat = np.array(
            [r["reference_policies_real_20seeds"]["final_controller"]["per_episode_rewards"] for r in runs],
            dtype=np.float64,
        )
        mean_real_ep_across_seeds = mean_real_ep_mat.mean(axis=0)
        const_ep = np.asarray(
            runs[0]["reference_policies_real_20seeds"]["constant"]["per_episode_rewards"],
            dtype=np.float64,
        )
        sr_ep = np.asarray(
            runs[0]["reference_policies_real_20seeds"]["smoothed_random"]["per_episode_rewards"],
            dtype=np.float64,
        )

        virt_per_start_mat = np.array(
            [r["selection"]["per_start_virtual_scores"] for r in runs], dtype=np.float64
        )
        virt_mean_per_start = virt_per_start_mat.mean(axis=0)

        tau_summaries[tau_key] = {
            "num_seeds": len(runs),
            "seeds": [r["config"]["cma_seed"] for r in runs],
            "best_seed_by_virtual": int(best_run["config"]["cma_seed"]),
            "selected_gen_mean_std": _mean_std([float(r["selection"]["selected_gen"]) for r in runs]),
            "virtual_score_mean_std": _mean_std([r["selection"]["best_virtual_score"] for r in runs]),
            "virtual_score_seed_avg_boot95": bootstrap_mean_ci(virt_mean_per_start, seed=701),
            "real_score_mean_std": _mean_std(
                [r["reference_policies_real_20seeds"]["final_controller"]["mean_reward"] for r in runs]
            ),
            "virtual_minus_real_gap_mean_std": _mean_std(
                [r["virtual_minus_real_gap"] for r in runs]
            ),
            "real_tiles_mean_std": _mean_std(
                [r["reference_policies_real_20seeds"]["final_controller"]["mean_tiles"] for r in runs]
            ),
            "real_distance_travelled_mean_std": _mean_std(
                [
                    r["reference_policies_real_20seeds"]["final_controller"][
                        "mean_distance_travelled"
                    ]
                    for r in runs
                ]
            ),
            "real_forward_speed_mean_std": _mean_std(
                [
                    r["reference_policies_real_20seeds"]["final_controller"]["mean_forward_speed"]
                    for r in runs
                ]
            ),
            "real_low_speed_steps_mean_std": _mean_std(
                [
                    r["reference_policies_real_20seeds"]["final_controller"][
                        "mean_low_speed_steps"
                    ]
                    for r in runs
                ]
            ),
            "real_on_road_mean_std": _mean_std(
                [r["reference_policies_real_20seeds"]["final_controller"]["mean_on_road"] for r in runs]
            ),
            "seed_behavior_labels": [
                r["reference_policies_real_20seeds"]["final_controller"]["behavior_label"]
                for r in runs
            ],
            "paired_vs_constant_seed_avg_boot95": bootstrap_mean_ci(
                mean_real_ep_across_seeds - const_ep, seed=702
            ),
            "paired_vs_smoothed_random_seed_avg_boot95": bootstrap_mean_ci(
                mean_real_ep_across_seeds - sr_ep, seed=703
            ),
            "dream_references_128starts": {
                "constant": runs[0]["reference_policies_dream_128starts"]["constant"],
                "smoothed_random": runs[0]["reference_policies_dream_128starts"]["smoothed_random"],
            },
            "exploitation_dream_decomp_mean_std": {
                "dream_expected_tiles": _mean_std(
                    [r["selection"]["dream_reward_decomposition"]["dream_expected_tiles_mean"] for r in runs]
                ),
                "expected_tile_credit": _mean_std(
                    [r["selection"]["dream_reward_decomposition"]["expected_tile_credit_mean"] for r in runs]
                ),
                "base_penalty": -20.0,
                "cal_tile_prob_first50": _mean_std(
                    [r["selection"]["dream_reward_decomposition"]["cal_tile_prob_first50"] for r in runs]
                ),
                "cal_tile_prob_last50": _mean_std(
                    [r["selection"]["dream_reward_decomposition"]["cal_tile_prob_last50"] for r in runs]
                ),
                "dream_head_reward": _mean_std(
                    [r["selection"]["dream_reward_decomposition"]["dream_head_reward_mean"] for r in runs]
                ),
            },
            "same_start_20seeds_dream_vs_real_mean_std": {
                "real_tiles": _mean_std(
                    [r["same_start_dream_vs_real_20seeds"]["real_tiles_mean"] for r in runs]
                ),
                "dream_tiles": _mean_std(
                    [r["same_start_dream_vs_real_20seeds"]["dream_tiles_mean"] for r in runs]
                ),
                "real_reward": _mean_std(
                    [r["same_start_dream_vs_real_20seeds"]["real_reward_mean"] for r in runs]
                ),
                "dream_reward": _mean_std(
                    [r["same_start_dream_vs_real_20seeds"]["dream_reward_mean"] for r in runs]
                ),
                "dream_decoded_on_road": _mean_std(
                    [r["same_start_dream_vs_real_20seeds"]["dream_decoded_on_road"] for r in runs]
                ),
                "real_abs_steer": _mean_std(
                    [r["same_start_dream_vs_real_20seeds"]["real_action_abs_steer"] for r in runs]
                ),
                "dream_abs_steer": _mean_std(
                    [r["same_start_dream_vs_real_20seeds"]["dream_action_abs_steer"] for r in runs]
                ),
                "real_gas": _mean_std(
                    [r["same_start_dream_vs_real_20seeds"]["real_action_gas"] for r in runs]
                ),
                "dream_gas": _mean_std(
                    [r["same_start_dream_vs_real_20seeds"]["dream_action_gas"] for r in runs]
                ),
                "real_brake": _mean_std(
                    [r["same_start_dream_vs_real_20seeds"]["real_action_brake"] for r in runs]
                ),
                "dream_brake": _mean_std(
                    [r["same_start_dream_vs_real_20seeds"]["dream_action_brake"] for r in runs]
                ),
            },
            "per_seed": [
                {
                    "seed": int(r["config"]["cma_seed"]),
                    "selected_gen": int(r["selection"]["selected_gen"]),
                    "virtual_score": float(r["selection"]["best_virtual_score"]),
                    "virtual_ci95": r["selection"]["best_virtual_ci95"],
                    "real_score": float(
                        r["reference_policies_real_20seeds"]["final_controller"]["mean_reward"]
                    ),
                    "real_score_std_eps": float(
                        r["reference_policies_real_20seeds"]["final_controller"]["std_reward"]
                    ),
                    "gap": float(r["virtual_minus_real_gap"]),
                    "real_tiles": float(
                        r["reference_policies_real_20seeds"]["final_controller"]["mean_tiles"]
                    ),
                    "real_distance": float(
                        r["reference_policies_real_20seeds"]["final_controller"][
                            "mean_distance_travelled"
                        ]
                    ),
                    "real_forward_speed": float(
                        r["reference_policies_real_20seeds"]["final_controller"][
                            "mean_forward_speed"
                        ]
                    ),
                    "real_low_speed_steps": float(
                        r["reference_policies_real_20seeds"]["final_controller"][
                            "mean_low_speed_steps"
                        ]
                    ),
                    "real_on_road": float(
                        r["reference_policies_real_20seeds"]["final_controller"]["mean_on_road"]
                    ),
                    "behavior_label": r["reference_policies_real_20seeds"]["final_controller"][
                        "behavior_label"
                    ],
                    "paired_vs_constant": r["paired_real_vs_constant"],
                    "paired_vs_smoothed_random": r["paired_real_vs_smoothed_random"],
                    "wall_seconds": float(r["timing"]["total_seconds"]),
                }
                for r in runs
            ],
        }

    curves_path = results_dir / "ctrl_baseline_curves.png"
    plot_curves_per_tau(by_tau, curves_path)
    best_visuals = generate_best_seed_visuals(best_runs, results_dir, device=device)

    first_run = next(iter(by_tau.values()))[0]
    real_refs_20 = {
        k: first_run["reference_policies_real_20seeds"][k]
        for k in ("constant", "smoothed_random", "road_follower")
    }
    recorded_r2 = compute_recorded_r2_window_stats(resolve_path("data/rollouts_r2"), 60, 260)

    summary_out = {
        "suite_config": {
            "taus": [float(t) for t in args.taus],
            "seeds": [int(s) for s in args.seeds],
            "generations": first_run["config"]["generations"],
            "popsize": first_run["config"]["popsize"],
            "rollouts_per_candidate": first_run["config"]["rollouts_per_candidate"],
            "virtual_eval": "128 fixed starts x 2 dream rollouts",
            "real_eval": "20 paired seeds (10000..10019), t=60..259",
            "real_monitor": "8 fixed seeds (20000..20007) every 20 gens (monitoring only)",
        },
        "real_reference_policies_20seeds": real_refs_20,
        "recorded_r2_t60_260": recorded_r2,
        "by_tau": tau_summaries,
        "artifacts": {
            "curves_png": str(curves_path),
            "best_seed_visuals": best_visuals,
        },
    }

    summary_path = results_dir / "ctrl_baseline_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)
    logger.info("Saved full Stage 2.7 summary to %s", summary_path)


if __name__ == "__main__":
    main()
