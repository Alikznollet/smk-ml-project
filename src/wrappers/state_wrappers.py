"""Wrappers for selecting a new Retro save state at each episode reset."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import gymnasium as gym
import numpy as np


def _base_track_name(state: str) -> str:
    return str(state).removesuffix(".state").split("@cp")[0]


class RandomStateWrapper(gym.Wrapper):
    """Choose a track on every reset, randomly (with optional weights) or in a cycle.

    In 'random' mode, sampling is two-level:
      1. Pick a base track according to self._p (uniform by default, updatable via set_state_weights).
      2. Pick uniformly among that track's available states (grid start + any @cp bank states).
    """

    def __init__(self, env, states: Sequence[str], mode: str = "random", inttype=None):
        super().__init__(env)
        self.states = tuple(str(state) for state in states if state)
        if not self.states:
            raise ValueError("RandomStateWrapper requires at least one state")
        if mode not in {"random", "cycle"}:
            raise ValueError("mode must be 'random' or 'cycle'")

        self.mode = mode
        self.inttype = inttype
        self._rng = np.random.default_rng()
        self._next_index = 0
        self.current_state: str | None = None

        grouped: dict[str, list[str]] = defaultdict(list)
        for s in self.states:
            grouped[_base_track_name(s)].append(s)
        self.tracks: tuple[str, ...] = tuple(grouped.keys())
        self._track_to_states: dict[str, tuple[str, ...]] = {
            k: tuple(v) for k, v in grouped.items()
        }
        self._p = np.full(len(self.tracks), 1.0 / len(self.tracks), dtype=np.float64)

    def set_state_weights(self, weights: Sequence[float]) -> None:
        """Update base-track sampling probabilities (called via VecEnv.env_method)."""
        arr = np.asarray(weights, dtype=np.float64)
        if arr.shape != (len(self.tracks),) or np.any(arr < 0) or arr.sum() <= 0:
            raise ValueError(f"Expected {len(self.tracks)} non-negative weights with positive sum, got {weights}")
        self._p = arr / arr.sum()

    def _select_state(self) -> str:
        if self.mode == "cycle":
            state = self.states[self._next_index % len(self.states)]
            self._next_index += 1
            return state
        track_idx = int(self._rng.choice(len(self.tracks), p=self._p))
        candidates = self._track_to_states[self.tracks[track_idx]]
        return candidates[int(self._rng.integers(0, len(candidates)))]

    def reset(self, **kwargs):
        seed = kwargs.get("seed")
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            if self.mode == "cycle":
                self._next_index = 0

        self.current_state = self._select_state()
        base_env = self.env.unwrapped
        load_state = getattr(base_env, "load_state", None)
        if load_state is None:
            raise AttributeError(
                "The underlying environment does not expose load_state(); "
                "RandomStateWrapper requires a Stable-Retro RetroEnv."
            )

        if self.inttype is None:
            load_state(self.current_state)
        else:
            load_state(self.current_state, inttype=self.inttype)

        obs, info = self.env.reset(**kwargs)
        info = dict(info or {})
        info["track_state"] = self.current_state
        info["base_track"] = _base_track_name(self.current_state)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info or {})
        if self.current_state is not None:
            info["track_state"] = self.current_state
            info["base_track"] = _base_track_name(self.current_state)
        return obs, reward, terminated, truncated, info
