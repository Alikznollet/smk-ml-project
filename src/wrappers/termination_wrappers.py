"""Episode-boundary wrappers for Super Mario Kart."""

from __future__ import annotations

import gymnasium as gym

# Fatal hazards only (32=pit, 36=lava, 38=OOB grass, 40=void/fall-off).
DEFAULT_BAD_SURFACES = (32, 34, 36, 38, 40)

# Recoverable walls tolerate a brief bounce (~25 wall frames per 500-frame window = 5.0),
# while deep water (34) stays lenient for Koopa Beach splashes.
DEFAULT_WEIGHTED_BAD_SURFACES = {
    128: 0.2,
    130: 0.2,
    132: 0.2,
}

class IgnoreStuckTruncationWrapper(gym.Wrapper):
    """Prevents ProgressShapingRewardWrapper from truncating during visual evaluation."""
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if truncated and isinstance(info, dict) and info.get("termination_reason") == "stuck":
            truncated = False
            info.pop("TimeLimit.truncated", None)
        return obs, reward, terminated, truncated, info

class RaceTerminationWrapper(gym.Wrapper):
    """End a race on finish, game-mode exit, repeated falls/wall hits, or a frame cap.

    This wrapper deliberately counts emulator frames, so it belongs inside
    observation/action/reward wrappers and outside the raw Retro environment.
    """

    RACING_MODE = 0x1C

    def __init__(
        self,
        env,
        finish_lap: int = 5,
        bad_surfaces: tuple[int, ...] = DEFAULT_BAD_SURFACES,
        max_bad_frames: float = 5,
        window: int = 500,
        max_frames: int = 20_000,
        weighted_bad_surfaces: dict[int, float] | None = None,
    ):
        super().__init__(env)
        if finish_lap < 1:
            raise ValueError("finish_lap must be at least 1")
        if max_bad_frames <= 0 or window <= 0 or max_frames <= 0:
            raise ValueError("max_bad_frames, window, and max_frames must be positive")

        self.finish_lap = int(finish_lap)
        self.bad_surfaces = tuple(int(surface) for surface in bad_surfaces)
        self.max_bad_frames = float(max_bad_frames)
        self.window = int(window)
        self.max_frames = int(max_frames)
        self.weighted_bad_surfaces = dict(
            DEFAULT_WEIGHTED_BAD_SURFACES if weighted_bad_surfaces is None else weighted_bad_surfaces
        )
        self._reset_counters()

    def _reset_counters(self) -> None:
        self._frames = 0
        self._bad = 0.0
        self._win = 0
        self._track_state = None

    def _read_track_state(self):
        """Read the selected state name from the underlying Retro environment."""
        try:
            return self.env.unwrapped.statename
        except (AttributeError, TypeError):
            return None

    def reset(self, **kwargs):
        self._reset_counters()
        obs, info = self.env.reset(**kwargs)
        info = dict(info or {})
        self._track_state = info.get("track_state") or self._read_track_state()
        if self._track_state is not None:
            info.setdefault("track_state", self._track_state)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info or {})
        self._frames += 1
        self._win += 1

        if self._track_state is None:
            self._track_state = info.get("track_state") or self._read_track_state()
        if self._track_state is not None:
            info.setdefault("track_state", self._track_state)

        termination_reason = None
        game_mode = info.get("getGameMode", self.RACING_MODE)
        if game_mode != self.RACING_MODE:
            terminated = True
            termination_reason = "game_mode_changed"

        lap = int(info.get("lap", 128))
        if self._frames >= 300 and lap - 128 >= self.finish_lap:
            terminated = True
            termination_reason = termination_reason or "race_finished"

        surface = info.get("surface")
        status = info.get("kart_status", 0)
        if status in (4, 6, 8):
            self._bad += 1.0
        elif surface in self.bad_surfaces and status != 2:
            self._bad += 1.0
        else:
            self._bad += float(self.weighted_bad_surfaces.get(surface, 0.0))

        if self._bad >= self.max_bad_frames:
            terminated = True
            termination_reason = termination_reason or "repeated_bad_surface"

        # Match the Lua counter's bounded 500-frame accumulation window.
        if self._win >= self.window:
            self._bad = 0.0
            self._win = 0

        if self._frames >= self.max_frames:
            truncated = True
            info["TimeLimit.truncated"] = not terminated
            termination_reason = termination_reason or "frame_limit"

        if termination_reason is not None:
            info["termination_reason"] = termination_reason

        return obs, reward, terminated, truncated, info
