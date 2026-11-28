"""Adaptive track sampling weights based on per-track progress."""

from __future__ import annotations

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from src.callbacks.track_logging import _track_tag
from src.wrappers.state_wrappers import _base_track_name


class AdaptiveTrackWeightCallback(BaseCallback):
    """Weight track sampling toward struggling tracks: w_i ∝ floor + (1 - norm_progress_i)."""

    def __init__(
        self,
        states: list[str],
        target_laps: float = 1.0,
        floor: float = 0.60,
        ema_alpha: float = 0.2,
        update_every_episodes: int = 8,
        verbose: int = 0,
    ):
        super().__init__(verbose=verbose)
        self.tracks = list(dict.fromkeys(_base_track_name(s) for s in states))
        self.target_laps = max(float(target_laps), 1e-3)
        self.floor = float(floor)
        self.ema_alpha = float(ema_alpha)
        self.update_every_episodes = max(int(update_every_episodes), 1)
        self._ema_progress = {t: 0.0 for t in self.tracks}
        self._episodes_since_update = 0

    def _on_step(self) -> bool:
        if len(self.tracks) <= 1:
            return True

        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for info, done in zip(infos, dones):
            if not done or not isinstance(info, dict):
                continue
            track = info.get("base_track") or _base_track_name(info.get("track_state", ""))
            if track not in self._ema_progress:
                continue

            if info.get("termination_reason") == "race_finished":
                progress = self.target_laps
            else:
                progress = float(info.get("progress_laps", 0.0))

            self._ema_progress[track] = (
                (1.0 - self.ema_alpha) * self._ema_progress[track] + self.ema_alpha * progress
            )
            self._episodes_since_update += 1

        if self._episodes_since_update >= self.update_every_episodes:
            self._episodes_since_update = 0
            raw = []
            for t in self.tracks:
                norm_prog = float(np.clip(self._ema_progress[t] / self.target_laps, 0.0, 1.0))
                raw.append(self.floor + (1.0 - norm_prog))
            weights = np.asarray(raw, dtype=np.float64)
            weights /= weights.sum()

            self.training_env.env_method("set_state_weights", weights.tolist())
            for t, w in zip(self.tracks, weights):
                self.logger.record(f"weights/{_track_tag(t)}", float(w))

        return True
