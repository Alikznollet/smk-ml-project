# wrappers/reward_wrappers.py
import math
import gymnasium as gym
import src.config.config as cfg

from src.utils.track_geometry import TrackWaypoints
from src.utils.rom_tables import load_ai_targets
# Surface IDs are kept in this wrapper module so a model's snapshotted reward
# implementation does not change when newer tracks introduce additional IDs.
ROAD_SURFACE = 64
SAND_SURFACE = 84
WALL_SURFACE = 128
FALL_SURFACE = 40
VOID_SURFACE = 32
DEEP_WATER_SURFACE = 34

class CheckpointProgressRewardWrapper(gym.RewardWrapper):
    """Simple Checkpoint Progress + Time-Decaying Direction Reward"""

    CHOICES = {
        "checkpoint_reward": {
            "1.0 (Standard)": 1.0,
            "2.0 (High)": 2.0,
            "5.0 (Very High)": 5.0,
        },
        "speed_bonus": {
            "0.0 (Off)": 0.0,
            "1.0 (Standard)": 1.0,
            "2.0 (High)": 2.0,
        },
        "direction_bonus": {
            "0.0 (Off - Checkpoints Only)": 0.0,
            "0.005 (Subtle Guide)": 0.005,
            "0.01 (Standard Guide)": 0.01,
            "0.02 (Strong Guide)": 0.02,
        },
        "decay_ticks": {
            "60 (1 second decay)": 60,
            "100 (~1.6 seconds - Default)": 100,
            "180 (3 seconds decay)": 180,
        },
        "tick_penalty": {
            "0.001 (Light)": 0.001,
            "0.002 (Standard)": 0.002,
            "0.005 (Strict)": 0.005,
        },
        "max_ticks_without_progress": {
            "180 (~3 seconds - Fast Reset)": 180,
            "300 (~5 seconds)": 300,
            "500 (~8.3 seconds)": 500,
        },
    }

    def __init__(
        self,
        env,
        checkpoint_reward: float = 1.0,
        speed_bonus: float = 1.0,
        direction_bonus: float = 0.01,
        decay_ticks: int = 100,
        tick_penalty: float = 0.002,
        max_ticks_without_progress: int = 300,
    ):
        super().__init__(env)
        self.checkpoint_reward = checkpoint_reward
        self.speed_bonus = speed_bonus
        self.direction_bonus = direction_bonus
        self.decay_ticks = decay_ticks
        self.tick_penalty = tick_penalty
        self.max_ticks_without_progress = max_ticks_without_progress

        targets = load_ai_targets(cfg.BASE_DIR.parent / "data/SuperMarioKart-Snes/rom.sfc")
        self.waypoints = TrackWaypoints(targets)

        self.highest_progress = None
        self.ticks_since_progress = 0

    def _progress(self, info) -> int:
        n = max(info.get("totalCheckpoints", 1), 1)
        # Note: in Super Mario Kart RAM, lap often starts at 128 (or 0).
        # Locking in `self.highest_progress` on frame 1 handles any starting lap offset automatically.
        return info.get("lap", 0) * n + info.get("current_checkpoint", 0)

    def _direction_reward(self, info, decay: float) -> float:
        """Small reward for driving on the road toward the next waypoint, scaled by time decay."""
        if self.direction_bonus <= 0.0 or decay <= 0.0:
            return 0.0

        # No bonus if off-road (64 = road), going backward, or stopped
        if info.get("surface", 64) != 64 or info.get("isTurnedAround", 0) > 0:
            return 0.0

        speed = info.get("kart1_speed", 0.0)
        if speed <= 0:
            return 0.0

        course = info.get("course")
        if course is None or not self.waypoints.has_course(course):
            return 0.0

        cp = info.get("current_checkpoint", 0)
        kx, ky = info.get("kart1_X", 0.0) / 4.0, info.get("kart1_Y", 0.0) / 4.0 # We divide by 4 because of storage "sub-pixel"
        heading = info.get("kart1_direction", 0.0)

        # Aim at the next checkpoint (ahead=1)
        tx, ty = self.waypoints.target(course, cp, ahead=1)
        rel_angle = self.waypoints.relative_angle(kx, ky, heading, tx, ty)

        # Only reward when facing toward the waypoint (cos > 0), scaled by speed and time decay
        alignment = max(0.0, math.cos(rel_angle))
        norm_speed = min(speed / 1000.0, 1.0)

        return self.direction_bonus * alignment * norm_speed * decay

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Initialize highest_progress to the starting checkpoint so Frame 1 doesn't give a free reward!
        self.highest_progress = None
        self.ticks_since_progress = 0
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        self.ticks_since_progress += 1

        progress = self._progress(info)

        if self.highest_progress is None:
            self.highest_progress = progress

        decay = max(0.0, 1.0 - self.ticks_since_progress / self.decay_ticks)

        if progress > self.highest_progress:
            if progress - self.highest_progress <= 3:
                reward = self.checkpoint_reward + self.speed_bonus * decay
                self.highest_progress = progress
                self.ticks_since_progress = 0
            else:
                reward = -self.tick_penalty
        else:
            reward = -self.tick_penalty + self._direction_reward(info, decay)

        if self.ticks_since_progress >= self.max_ticks_without_progress:
            truncated = True
            info["TimeLimit.truncated"] = not terminated

        return obs, reward, terminated, truncated, info
