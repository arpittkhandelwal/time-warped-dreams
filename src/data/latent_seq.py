"""Sequence dataset over encoded CarRacing latent episodes with per-batch resampling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class EpisodeLatents:
    """In-memory post-skip latent trajectory for one episode (active dims only)."""

    episode_id: int
    mu: np.ndarray  # (T_post, D) float32
    std: np.ndarray  # (T_post, D) float32
    actions: np.ndarray  # (T_post, 3) float32
    rewards: np.ndarray  # (T_post,) float32
    tile_event: np.ndarray  # (T_post,) float32
    done_terminated: np.ndarray  # (T_post,) float32
    source: str = "v1"
    skip_frames: int = 50


def load_active_dims(active_dims_path: Path) -> list[int]:
    """Load the active latent dimension indices from ``data/active_dims.json``."""
    with open(active_dims_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return [int(i) for i in payload["active_dims"]]


def load_split_episodes(
    latents_dir: Path,
    episode_ids: list[int],
    active_dims: list[int],
    max_steps: int = 1000,
    source: str = "v1",
) -> list[EpisodeLatents]:
    """Load post-skip latent episodes for a split into RAM (~100 MB total)."""
    episodes: list[EpisodeLatents] = []
    dims_idx = np.asarray(active_dims, dtype=np.int64)

    for ep_id in episode_ids:
        path = latents_dir / f"episode_{ep_id:05d}.npz"
        with np.load(path) as data:
            mu_all = data["mu"]
            logvar_all = data["logvar"]
            actions_all = data["actions"]
            rewards_all = data["rewards"]
            tile_all = data["tile_event"]
            skip_frames = int(data["skip_frames"])

        ep_len = len(rewards_all)
        if ep_len <= skip_frames + 1:
            continue

        # done_terminated is True ONLY on the final step of early terminations (T < max_steps)
        done_terminated = np.zeros(ep_len, dtype=np.float32)
        if ep_len < max_steps:
            done_terminated[-1] = 1.0

        mu_post = mu_all[skip_frames:, dims_idx].astype(np.float32, copy=True)
        std_post = np.exp(0.5 * logvar_all[skip_frames:, dims_idx]).astype(
            np.float32, copy=False
        )
        episodes.append(
            EpisodeLatents(
                episode_id=ep_id,
                mu=mu_post,
                std=std_post,
                actions=actions_all[skip_frames:].astype(np.float32, copy=True),
                rewards=rewards_all[skip_frames:].astype(np.float32, copy=True),
                tile_event=tile_all[skip_frames:].astype(np.float32, copy=True),
                done_terminated=done_terminated[skip_frames:],
                source=source,
                skip_frames=skip_frames,
            )
        )
    return episodes


def load_v1_v2_splits(
    splits_path: Path,
    latents_v1_dir: Path,
    latents_r2_dir: Optional[Path],
    active_dims: list[int],
    max_episodes: Optional[int] = None,
) -> dict[str, list[EpisodeLatents]]:
    """Load episodes from either ``splits.json`` (v1) or ``splits_v2.json`` (v1 + r2)."""
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    if "train_v1" in splits:
        assert latents_r2_dir is not None, "latents_r2_dir required for splits_v2.json"
        tr_v1_ids = [int(x) for x in splits["train_v1"]]
        va_v1_ids = [int(x) for x in splits["val_v1"]]
        tr_r2_ids = [int(x) for x in splits["train_r2"]]
        va_r2_ids = [int(x) for x in splits["val_r2"]]
        if max_episodes is not None:
            tr_v1_ids = tr_v1_ids[:max_episodes]
            va_v1_ids = va_v1_ids[: max(1, max_episodes // 10)]
            tr_r2_ids = tr_r2_ids[:max_episodes]
            va_r2_ids = va_r2_ids[: max(1, max_episodes // 10)]

        tr_v1 = load_split_episodes(latents_v1_dir, tr_v1_ids, active_dims, source="v1")
        va_v1 = load_split_episodes(latents_v1_dir, va_v1_ids, active_dims, source="v1")
        tr_r2 = load_split_episodes(latents_r2_dir, tr_r2_ids, active_dims, source="r2")
        va_r2 = load_split_episodes(latents_r2_dir, va_r2_ids, active_dims, source="r2")
        return {
            "train": tr_v1 + tr_r2,
            "val_all": va_v1 + va_r2,
            "val_v1": va_v1,
            "val_r2": va_r2,
        }

    tr_ids = [int(x) for x in splits["train"]]
    va_ids = [int(x) for x in splits["val"]]
    if max_episodes is not None:
        n_val = max(1, int(round(max_episodes * 0.1)))
        n_train = max(1, max_episodes - n_val)
        tr_ids = tr_ids[:n_train]
        va_ids = va_ids[:n_val]
    tr = load_split_episodes(latents_v1_dir, tr_ids, active_dims, source="v1")
    va = load_split_episodes(latents_v1_dir, va_ids, active_dims, source="v1")
    return {"train": tr, "val_all": va, "val_v1": va, "val_r2": []}


class LatentSequenceDataset(Dataset):
    """Windowed sequence dataset that resamples z ~ N(mu, sigma) per batch.

    In training mode (``deterministic=False``), each ``__getitem__`` draws a
    random window of length ``seq_len`` (needing ``seq_len + 1`` consecutive
    post-skip steps) without crossing episode boundaries, weighted uniformly over
    all valid start positions. In validation mode (``deterministic=True``),
    strided windows are pre-indexed and sampled with fixed noise for repeatable
    evaluation.
    """

    def __init__(
        self,
        episodes: list[EpisodeLatents],
        seq_len: int = 64,
        seed: int = 42,
        deterministic: bool = False,
        samples_per_epoch: Optional[int] = None,
        val_stride: Optional[int] = None,
        max_done_pos_weight: float = 100.0,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.deterministic = deterministic
        self.rng = np.random.default_rng(seed)

        # Keep only episodes long enough to form at least one (seq_len + 1) slice
        self.episodes = [ep for ep in episodes if len(ep.mu) >= seq_len + 1]
        if not self.episodes:
            raise ValueError(f"No episodes have length >= seq_len + 1 ({seq_len + 1}).")

        self.valid_starts = np.array(
            [len(ep.mu) - seq_len for ep in self.episodes], dtype=np.int64
        )
        self.cum_starts = np.cumsum(self.valid_starts)
        self.total_valid_windows = int(self.cum_starts[-1])

        # Compute dataset-wide positive/negative counts for done_terminated pos_weight
        total_steps = sum(len(ep.done_terminated) - 1 for ep in self.episodes)
        pos_done = sum(float(ep.done_terminated[1:].sum()) for ep in self.episodes)
        neg_done = max(total_steps - pos_done, 0.0)
        self.raw_done_pos_weight = float(neg_done / max(pos_done, 1.0))
        self.done_pos_weight = float(min(self.raw_done_pos_weight, max_done_pos_weight))

        pos_tile = sum(float(ep.tile_event[1:].sum()) for ep in self.episodes)
        self.tile_pos_rate = float(pos_tile / max(total_steps, 1))

        if deterministic:
            stride = val_stride if val_stride is not None else seq_len
            self.fixed_windows: list[tuple[int, int]] = []
            for ep_idx, ep in enumerate(self.episodes):
                max_start = len(ep.mu) - (seq_len + 1)
                for s in range(0, max_start + 1, stride):
                    self.fixed_windows.append((ep_idx, s))
                # Always include the tail window so episode ends (and terminals) are covered
                if max_start > 0 and (max_start % stride) != 0:
                    self.fixed_windows.append((ep_idx, max_start))
            self._length = len(self.fixed_windows)
        else:
            self.fixed_windows = []
            # Default: ~16 random windows per episode per epoch
            self._length = (
                samples_per_epoch
                if samples_per_epoch is not None
                else len(self.episodes) * 16
            )

    def __len__(self) -> int:
        return self._length

    def _slice_window(
        self, ep: EpisodeLatents, start: int, rng: np.random.Generator
    ) -> dict[str, torch.Tensor]:
        end = start + self.seq_len + 1
        mu_win = ep.mu[start:end]
        std_win = ep.std[start:end]

        eps = rng.standard_normal(size=mu_win.shape).astype(np.float32)
        z_win = mu_win + std_win * eps

        z_in = torch.from_numpy(z_win[:-1].copy())
        a_in = torch.from_numpy(ep.actions[start : start + self.seq_len].copy())
        z_target = torch.from_numpy(z_win[1:].copy())
        tile_target = torch.from_numpy(ep.tile_event[start + 1 : end].copy())
        reward_target = torch.from_numpy(ep.rewards[start + 1 : end].copy())
        done_target = torch.from_numpy(ep.done_terminated[start + 1 : end].copy())

        return {
            "z_in": z_in,
            "a_in": a_in,
            "z_target": z_target,
            "tile_target": tile_target,
            "reward_target": reward_target,
            "done_target": done_target,
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.deterministic:
            ep_idx, start = self.fixed_windows[idx]
            local_rng = np.random.default_rng(100000 + idx)
            return self._slice_window(self.episodes[ep_idx], start, local_rng)

        # Sample uniformly across all valid (episode, start) positions
        global_pos = int(self.rng.integers(0, self.total_valid_windows))
        ep_idx = int(np.searchsorted(self.cum_starts, global_pos, side="right"))
        prev_cum = int(self.cum_starts[ep_idx - 1]) if ep_idx > 0 else 0
        start = global_pos - prev_cum
        return self._slice_window(self.episodes[ep_idx], start, self.rng)


def compute_train_baselines(episodes: list[EpisodeLatents]) -> tuple[np.ndarray, float]:
    """Compute per-dim mean latent (D,) and scalar mean step reward from train split."""
    total_frames = sum(len(ep.mu) for ep in episodes)
    mu_sum = np.zeros(episodes[0].mu.shape[1], dtype=np.float64)
    reward_sum = 0.0
    for ep in episodes:
        mu_sum += ep.mu.sum(axis=0, dtype=np.float64)
        reward_sum += float(ep.rewards.sum(dtype=np.float64))
    mean_mu = (mu_sum / total_frames).astype(np.float32)
    mean_reward = float(reward_sum / total_frames)
    return mean_mu, mean_reward


def compute_train_gaussian_stats(episodes: list[EpisodeLatents]) -> dict[str, np.ndarray]:
    """Compute train-split marginal and one-step residual Gaussian stats on active dims."""
    d_dim = episodes[0].mu.shape[1]
    total_frames = 0
    total_trans = 0

    mu_sum = np.zeros(d_dim, dtype=np.float64)
    mu_sq_sum = np.zeros(d_dim, dtype=np.float64)
    var_post_sum = np.zeros(d_dim, dtype=np.float64)

    mu_diff_sq_sum = np.zeros(d_dim, dtype=np.float64)
    z_diff_var_sum = np.zeros(d_dim, dtype=np.float64)

    for ep in episodes:
        total_frames += len(ep.mu)
        mu64 = ep.mu.astype(np.float64)
        var64 = np.square(ep.std.astype(np.float64))
        mu_sum += mu64.sum(axis=0)
        mu_sq_sum += np.square(mu64).sum(axis=0)
        var_post_sum += var64.sum(axis=0)

        if len(ep.mu) > 1:
            total_trans += len(ep.mu) - 1
            diff_mu = mu64[1:] - mu64[:-1]
            diff_sq = np.square(diff_mu)
            mu_diff_sq_sum += diff_sq.sum(axis=0)
            # Var(z_{t+1} - z_t) = E[(mu_{t+1}-mu_t)^2] + E[var_{t+1}] + E[var_t]
            z_diff_var_sum += (diff_sq + var64[1:] + var64[:-1]).sum(axis=0)

    mean_mu = mu_sum / total_frames
    std_mu = np.sqrt(np.maximum(mu_sq_sum / total_frames - np.square(mean_mu), 1e-8))
    std_z = np.sqrt(
        np.maximum(
            (mu_sq_sum + var_post_sum) / total_frames - np.square(mean_mu),
            1e-8,
        )
    )
    std_mu_res = np.sqrt(np.maximum(mu_diff_sq_sum / total_trans, 1e-8))
    std_z_res = np.sqrt(np.maximum(z_diff_var_sum / total_trans, 1e-8))

    return {
        "mean_mu": mean_mu.astype(np.float32),
        "std_mu": std_mu.astype(np.float32),
        "std_z": std_z.astype(np.float32),
        "std_mu_res": std_mu_res.astype(np.float32),
        "std_z_res": std_z_res.astype(np.float32),
    }
