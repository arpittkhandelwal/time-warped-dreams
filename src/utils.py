"""Shared utilities for seeding, path management, logging, and env creation."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Optional, Union

import gymnasium as gym
import numpy as np


def get_project_root() -> Path:
    """Return the root directory of the repository."""
    return Path(__file__).resolve().parent.parent


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create a directory (and parents) if it does not exist, returning its Path."""
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def resolve_path(path: Union[str, Path]) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    return get_project_root() / p


def set_seed(seed: int) -> np.random.Generator:
    """Seed Python's random module, NumPy, and PyTorch (if installed).

    Returns a fresh NumPy Generator initialized with ``seed``.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return np.random.default_rng(seed)


def setup_logger(
    name: str = "time_warped_dreams",
    level: int = logging.INFO,
) -> logging.Logger:
    """Create or retrieve a formatted console logger without duplicate handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(level)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def make_car_racing_env(
    render_mode: Optional[str] = None,
    **kwargs: Any,
) -> tuple[gym.Env[Any, Any], str]:
    """Instantiate CarRacing-v3, falling back to CarRacing-v2 if v3 is unavailable.

    Returns a tuple of ``(env, env_id)``.
    """
    for env_id in ("CarRacing-v3", "CarRacing-v2"):
        try:
            env = gym.make(env_id, render_mode=render_mode, **kwargs)
            return env, env_id
        except gym.error.NameNotFound:
            continue
    raise RuntimeError(
        "Neither 'CarRacing-v3' nor 'CarRacing-v2' is registered in gymnasium."
    )
