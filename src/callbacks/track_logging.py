"""TensorBoard logging split by track, plus held-out generalization evaluation."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


def _track_tag(track_state: str) -> str:
    """Convert state names into stable, TensorBoard-friendly tag fragments."""
    # Group harvested mid-race states (Track@cp12) under their base track tag.
    value = str(track_state).removesuffix(".state").split("@cp")[0]
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-")
    return value or "unknown"


class TrackLoggingCallback(BaseCallback):
    """Record per-track reward, length, progress (laps), and termination reason rates."""

    def __init__(self, verbose: int = 0):
        super().__init__(verbose=verbose)
        self._running_rewards: list[float] = []
        self._running_lengths: list[int] = []
        self._current_states: list[str | None] = []
        self._episode_counts = defaultdict(int)
        self._reason_counts: dict[str, defaultdict[str, int]] = defaultdict(lambda: defaultdict(int))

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

            if isinstance(info, dict) and "progress_laps" in info:
                self.logger.record_mean(f"track/{tag}/progress_laps", float(info["progress_laps"]))

            self._episode_counts[tag] += 1
            total = self._episode_counts[tag]
            self.logger.record(f"track/{tag}/episodes", total)

            reason = (info.get("termination_reason") if isinstance(info, dict) else None) or "other"
            self._reason_counts[tag][reason] += 1
            for r_name, r_count in self._reason_counts[tag].items():
                self.logger.record(f"track/{tag}/reason/{r_name}", r_count / total)

            self._running_rewards[index] = 0.0
            self._running_lengths[index] = 0
            self._current_states[index] = None

        return True


class HeldOutEvalCallback(BaseCallback):
    """Evaluate deterministically on held-out tracks and log under heldout/*."""

    def __init__(
        self,
        eval_env,
        n_eval_episodes: int,
        eval_freq: int,
        best_model_save_path: str | Path | None = None,
        deterministic: bool = True,
        max_progress_laps: float | None = None,
        verbose: int = 0,
    ):
        super().__init__(verbose=verbose)
        self.eval_env = eval_env
        self.n_eval_episodes = int(n_eval_episodes)
        self.eval_freq = max(int(eval_freq), 1)
        self.best_model_save_path = Path(best_model_save_path) if best_model_save_path else None
        self.deterministic = deterministic
        self.max_progress_laps = max_progress_laps
        self.best_mean_progress = -np.inf
        self._meta_path = (
            self.best_model_save_path / "best_heldout_meta.json"
            if self.best_model_save_path
            else None
        )
        if self._meta_path is not None and self._meta_path.exists():
            try:
                data = json.loads(self._meta_path.read_text(encoding="utf-8"))
                self.best_mean_progress = float(data.get("best_mean_progress", -np.inf))
            except Exception:
                pass

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        all_progress = []
        all_rewards = []

        for _ in range(self.n_eval_episodes):
            obs = self.eval_env.reset()
            ep_reward = 0.0
            done = False
            last_info = {}

            while not done:
                action, _ = self.model.predict(obs, deterministic=self.deterministic)
                obs, rewards, dones, infos = self.eval_env.step(action)
                ep_reward += float(rewards[0])
                done = bool(dones[0])
                last_info = infos[0] if infos else {}

            tag = _track_tag(last_info.get("track_state", "unknown"))
            progress = float(last_info.get("progress_laps", 0.0))
            if self.max_progress_laps is not None:
                progress = min(progress, self.max_progress_laps)

            all_progress.append(progress)
            all_rewards.append(ep_reward)

            self.logger.record(f"heldout/{tag}/progress_laps", progress)
            self.logger.record(f"heldout/{tag}/episode_reward", ep_reward)

        mean_progress = float(np.mean(all_progress))
        mean_reward = float(np.mean(all_rewards))
        self.logger.record("heldout/mean_progress_laps", mean_progress)
        self.logger.record("heldout/mean_episode_reward", mean_reward)

        if self.best_model_save_path and mean_progress > self.best_mean_progress:
            self.best_mean_progress = mean_progress
            self.model.save(str(self.best_model_save_path / "best_heldout_model"))
            if self._meta_path is not None:
                self._meta_path.write_text(
                    json.dumps({"best_mean_progress": self.best_mean_progress}, indent=2),
                    encoding="utf-8",
                )

        return True
