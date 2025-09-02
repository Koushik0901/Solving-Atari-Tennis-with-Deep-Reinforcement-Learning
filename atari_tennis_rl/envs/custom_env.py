from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import numpy as np

from typing import Any

try:
    import gymnasium as gym  # preferred modern API
    GymWrapperBase: Any = gym.Wrapper
    GymActionWrapperBase: Any = gym.ActionWrapper
    GymSpaces: Any = gym.spaces
except Exception:  # fallback for legacy gym
    try:
        import gym  # type: ignore
        GymWrapperBase = gym.Wrapper  # type: ignore[attr-defined]
        GymActionWrapperBase = gym.ActionWrapper  # type: ignore[attr-defined]
        GymSpaces = gym.spaces  # type: ignore[attr-defined]
    except Exception:
        # Very minimal fallbacks for static analysis; not for real runtime use
        class _WrapperFallback:  # noqa: D401
            def __init__(self, env):
                self.env = env

        class _ActionWrapperFallback(_WrapperFallback):
            pass

        class _SpacesFallback:
            class Discrete:  # noqa: D401
                def __init__(self, n):
                    self.n = n

        GymWrapperBase = _WrapperFallback
        GymActionWrapperBase = _ActionWrapperFallback
        GymSpaces = _SpacesFallback


class HumanStartsAtariEnv(GymWrapperBase):
    """Wrap an Atari env and reset from a random human-start state loaded from an .npy file.

    Assumptions:
    - The .npy file contains an array of raw ALE emulator states saved via ALE's saveState.
    - The underlying env exposes `env.unwrapped.ale.restoreState`.
    """

    def __init__(self, env: gym.Env, human_starts_path: Optional[str | Path] = None):
        super().__init__(env)
        self._human_starts: Optional[np.ndarray] = None
        if human_starts_path:
            p = Path(human_starts_path)
            if p.exists():
                # Load as object array if needed (ALE states are bytes)
                self._human_starts = np.load(str(p), allow_pickle=True)
            else:
                raise FileNotFoundError(f"Human starts file not found: {p}")

    def reset(self, *args, **kwargs):
        out = self.env.reset(*args, **kwargs)
        if isinstance(out, tuple) and len(out) == 2:
            obs, info = out
        else:
            obs, info = out, {}
        if self._human_starts is not None and len(self._human_starts) > 0:
            idx = random.randrange(len(self._human_starts))
            start_state = self._human_starts[idx]
            # Restore ALE state
            try:
                self.env.unwrapped.ale.restoreState(start_state)
                # After restoring, render/observe to sync observation
                out2 = self.env.reset()
                if isinstance(out2, tuple) and len(out2) == 2:
                    obs, info = out2
                else:
                    obs, info = out2, {}
            except Exception as e:
                # If restoreState is not available or fails, continue without human start
                print(f"[HumanStartsAtariEnv] restoreState failed: {e}")
        return obs, info


from stable_baselines3.common.vec_env import VecEnvWrapper


class CustomTennisRewardWrapper(VecEnvWrapper):
    """VecEnvWrapper implementing a shaped reward similar to the provided snippet."""

    def __init__(self, venv):
        super().__init__(venv)
        self.previous_score = 0.0
        self.consecutive_hits = 0.0

    def reset(self):
        self.previous_score = 0.0
        self.consecutive_hits = 0.0
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()

        for i in range(len(rewards)):
            r = rewards[i]
            if r != 0:
                rewards[i] = 1.0 if r > 0 else -1.0
                self.consecutive_hits = 0.0
            else:
                if self.previous_score == 0:
                    self.consecutive_hits += 0.5
                rewards[i] += self.consecutive_hits

            if dones[i]:
                info = infos[i] if i < len(infos) else {}
                ep = info.get("episode") or info.get("final_info") or {}
                score = ep.get("r", 0)
                if score > 0:
                    rewards[i] += 5.0
                elif score < 0:
                    rewards[i] -= 5.0

            self.previous_score = rewards[i]

        return obs, rewards, dones, infos

class LimitedActionWrapper(GymActionWrapperBase):
    def __init__(self, env, allowed_actions: Optional[list[int]] = None):
        super().__init__(env)
        if allowed_actions is None:
            # Default from the snippet: [0,2,3,4,5]
            allowed_actions = [0, 2, 3, 4, 5]
        self.allowed_actions = allowed_actions
        self.action_space = GymSpaces.Discrete(len(self.allowed_actions))

    def action(self, action):
        return self.allowed_actions[action]
