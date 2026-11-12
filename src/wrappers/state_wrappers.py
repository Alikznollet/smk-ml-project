"""Wrappers for selecting a new Retro save state at each episode reset."""

from __future__ import annotations

from collections.abc import Sequence

import gymnasium as gym
import numpy as np


class RandomStateWrapper(gym.Wrapper):
    """Choose a track on every reset, randomly or in a deterministic cycle.

    ``RetroEnv.load_state`` replaces the initial emulator state, and the next
    ``reset`` applies it.  The selected state is also copied into ``info`` on
    reset and every subsequent step for logging and diagnostics.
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

    def _select_state(self) -> str:
        if self.mode == "cycle":
            state = self.states[self._next_index % len(self.states)]
            self._next_index += 1
            return state
        return self.states[int(self._rng.integers(0, len(self.states)))]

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
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info or {})
        if self.current_state is not None:
            info["track_state"] = self.current_state
        return obs, reward, terminated, truncated, info
