"""TensorBoard logging split by the track used for each completed episode."""

from __future__ import annotations

import re
from collections import defaultdict

from stable_baselines3.common.callbacks import BaseCallback


def _track_tag(track_state: str) -> str:
    """Convert state names into stable, TensorBoard-friendly tag fragments."""
    value = str(track_state).removesuffix(".state")
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-")
    return value or "unknown"


class TrackLoggingCallback(BaseCallback):
    """Record per-track mean episode reward and length to TensorBoard.

    Monitor's ``info['episode']`` is preferred for episode totals; local
    accumulators are retained as a fallback for environments without Monitor.
    """

    def __init__(self, verbose: int = 0):
        super().__init__(verbose=verbose)
        self._running_rewards: list[float] = []
        self._running_lengths: list[int] = []
        self._current_states: list[str | None] = []
        self._episode_counts = defaultdict(int)

    def _on_training_start(self) -> None:
        n_envs = int(self.training_env.num_envs)
        self._running_rewards = [0.0] * n_envs
        self._running_lengths = [0] * n_envs
        self._current_states = [None] * n_envs

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        rewards = self.locals.get("rewards", [])
        dones = self.locals.get("dones", [])

        for index, info in enumerate(infos):
            reward = float(rewards[index]) if index < len(rewards) else 0.0
            done = bool(dones[index]) if index < len(dones) else False
            self._running_rewards[index] += reward
            self._running_lengths[index] += 1

            state = info.get("track_state") if isinstance(info, dict) else None
            if state:
                self._current_states[index] = str(state)

            if not done:
                continue

            state = (str(state) if state else self._current_states[index]) or "unknown"
            episode = info.get("episode", {}) if isinstance(info, dict) else {}
            episode_reward = float(episode.get("r", self._running_rewards[index]))
            episode_length = float(episode.get("l", self._running_lengths[index]))
            tag = _track_tag(state)

            self.logger.record_mean(f"track/{tag}/episode_reward", episode_reward)
            self.logger.record_mean(f"track/{tag}/episode_length", episode_length)
            self._episode_counts[tag] += 1
            self.logger.record(f"track/{tag}/episodes", self._episode_counts[tag])

            self._running_rewards[index] = 0.0
            self._running_lengths[index] = 0
            self._current_states[index] = None

        return True
