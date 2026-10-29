# wrappers/reward_wrappers.py
import math
import gymnasium as gym
import src.config.config as cfg

from src.utils.track_geometry import TrackWaypoints
from src.utils.rom_tables import load_ai_targets


class DefaultRewardWrapper(gym.RewardWrapper):
    """Environment Reward (scenario.json / Lua)"""

    def reward(self, reward):
        return reward


class SpeedBonusRewardWrapper(gym.RewardWrapper):
    """Environment Reward + Speed Bonus"""

    CHOICES = {
        "speed_scale": {
            "0.005 (Subtle)": 0.005,
            "0.01 (Default)": 0.01,
            "0.02 (Aggressive)": 0.02,
        }
    }

    def __init__(self, env, speed_scale: float = 0.01):
        super().__init__(env)
        self.speed_scale = speed_scale

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward += self.speed_scale * info.get("kart1_speed", 0)
        return obs, reward, terminated, truncated, info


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
        kx, ky = info.get("kart1_X", 0.0), info.get("kart1_Y", 0.0)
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
        self.highest_progress = self._progress(info) if info else None
        self.ticks_since_progress = 0
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        self.ticks_since_progress += 1

        progress = self._progress(info)

        # Lock in baseline on the very first step if reset() didn't have info populated yet
        if self.highest_progress is None:
            self.highest_progress = progress

        # Decay factor: starts at 1.0 right after a checkpoint, linearly drops to 0.0 at `decay_ticks`
        decay = max(0.0, 1.0 - self.ticks_since_progress / self.decay_ticks)

        # Only reward if we reached a BRAND NEW checkpoint (impossible to farm the same checkpoint twice)
        if progress > self.highest_progress:
            # Guard against SNES lap-underflow glitch (driving backward across the start/finish line)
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


class MarioKartRewardWrapperV1(gym.RewardWrapper):
    """V1 Reward Function (Strict Road & Fast-Fail Penalties)"""

    CHOICES = {
        "checkpoint_reward": [5.0, 10.0, 20.0],
        "death_penalty": {
            "5.0 (Gentle)": 5.0,
            "10.0 (Moderate)": 10.0,
            "20.0 (Strict - Default)": 20.0,
        },
        "wrong_way_penalty": {
            "10.0 (Gentle)": 10.0,
            "25.0 (Moderate)": 25.0,
            "50.0 (Strict - Default)": 50.0,
        },
        "max_off_road_frames": {
            "15 (0.25s - Strict Default)": 15,
            "30 (0.5s - Forgiving)": 30,
            "60 (1.0s - Allow Corner Cuts)": 60,
        },
        "max_lazy_frames": {
            "60 (1.0s)": 60,
            "120 (2.0s - Default)": 120,
            "240 (4.0s)": 240,
        },
        "max_episode_frames": {
            "3600 (1 minute)": 3600,
            "7200 (2 minutes - Default)": 7200,
            "10800 (3 minutes)": 10800,
        },
    }

    def __init__(
        self,
        env,
        checkpoint_reward: float = 10.0,
        death_penalty: float = 20.0,
        wrong_way_penalty: float = 50.0,
        max_off_road_frames: int = 15,
        max_lazy_frames: int = 120,
        max_episode_frames: int = 7200,
    ):
        super().__init__(env)
        self.checkpoint_reward = checkpoint_reward
        self.death_penalty = death_penalty
        self.wrong_way_penalty = wrong_way_penalty
        self.max_off_road_frames = max_off_road_frames
        self.max_lazy_frames = max_lazy_frames
        self.max_episode_frames = max_episode_frames
        self._reset_state()

    def _reset_state(self):
        self.highest_checkpoint_reached = None
        self.current_lap = 0
        self.total_frames = 0
        self.frames_off_road = 0
        self.frames_lazy = 0

    def reset(self, **kwargs):
        self._reset_state()
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.total_frames += 1

        checkpoint = info.get("current_checkpoint", 0)
        total_cps = max(info.get("totalCheckpoints", 12), 1)
        lap = info.get("lap", 0)
        is_reversed = info.get("isTurnedAround", 0)
        speed = info.get("kart1_speed", 0)
        surface = info.get("surface", 64)  # Default to Road

        absolute_progress = (lap * total_cps) + checkpoint
        custom_reward = 0.0

        # Lock in the starting line on Frame 1
        if self.highest_checkpoint_reached is None:
            self.highest_checkpoint_reached = absolute_progress

        # 1. DENSE REWARD: Only reward momentum if on the Road (64)!
        if speed > 10 and surface == 64:
            custom_reward += speed / 1000.0

        # 2. THE WRONG WAY CHECK
        if is_reversed > 0:
            terminated = True
            custom_reward -= self.wrong_way_penalty

        # 3. THE CHECKPOINT CHECK
        if absolute_progress > self.highest_checkpoint_reached:
            self.highest_checkpoint_reached = absolute_progress
            custom_reward += self.checkpoint_reward

        # 4. THE SURFACE FAST-FAIL
        if surface == 128:
            # Hit a wall: Instant death.
            terminated = True
            custom_reward -= self.death_penalty
        elif surface == 84:
            # Hit the sand: Start the off-road death timer
            self.frames_off_road += 1
            custom_reward -= 0.1
        else:
            # Back on the road, reset the timer!
            self.frames_off_road = 0

        if self.frames_off_road > self.max_off_road_frames:
            terminated = True
            custom_reward -= self.death_penalty

        # 5. THE LAZY TIMER (Anti-Pacifist Fix)
        if self.total_frames > 300:
            if speed < 100:
                self.frames_lazy += 1
            else:
                self.frames_lazy = 0

            if self.frames_lazy > self.max_lazy_frames:
                terminated = True
                custom_reward -= self.death_penalty

        # 6. TIME LIMIT CHECK (Failsafe timeout -> truncated, not terminated)
        if self.total_frames > self.max_episode_frames:
            truncated = True
            info["TimeLimit.truncated"] = not terminated

        if terminated or truncated:
            self._reset_state()

        return obs, custom_reward, terminated, truncated, info
