from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List, Tuple

try:
    import gymnasium as gym
except Exception:  # fallback for legacy gym
    import gym  # type: ignore

from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecEnv, VecFrameStack

from .custom_env import HumanStartsAtariEnv, LimitedActionWrapper


@dataclass
class EnvConfig:
    env_id: str = "ALE/Tennis-v5"
    n_envs: int = 1
    frame_stack: int = 4
    seed: Optional[int] = None
    human_starts_path: Optional[str] = None
    allowed_actions: Optional[List[int]] = None


def _compose_wrappers(env: gym.Env, human_starts_path: Optional[str], allowed_actions: Optional[List[int]]):
    if human_starts_path:
        env = HumanStartsAtariEnv(env, human_starts_path)
    if allowed_actions:
        env = LimitedActionWrapper(env, allowed_actions)
    return env


def make_tennis_vec_env(
    env_id: str = "ALE/Tennis-v5",
    n_envs: int = 1,
    frame_stack: int = 4,
    seed: Optional[int] = None,
    human_starts_path: Optional[str] = None,
    allowed_actions: Optional[List[int]] = None,
) -> VecEnv:
    """Create an Atari Tennis VecEnv with optional human-starts and limited actions, then frame-stack."""

    env = make_atari_env(env_id, n_envs=n_envs, seed=seed)
    # Apply wrappers to underlying envs if available (Dummy/Subproc VecEnvs)
    if hasattr(env, "envs") and isinstance(env.envs, list):  # type: ignore[attr-defined]
        env.envs = [  # type: ignore[assignment]
            _compose_wrappers(e, human_starts_path, allowed_actions) for e in env.envs  # type: ignore[index]
        ]
    env = VecFrameStack(env, n_stack=frame_stack)
    return env


def make_env_from_config(cfg: EnvConfig) -> VecEnv:
    return make_tennis_vec_env(
        env_id=cfg.env_id,
        n_envs=cfg.n_envs,
        frame_stack=cfg.frame_stack,
        seed=cfg.seed,
        human_starts_path=cfg.human_starts_path,
        allowed_actions=cfg.allowed_actions,
    )
