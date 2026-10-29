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
    """Potential-Based Checkpoint & Waypoint Shaping Reward"""

    CHOICES = {
        "lap_reward": {
            "5.0 (Low)": 5.0,
            "10.0 (Standard)": 10.0,
            "20.0 (High)": 20.0,
        },
        "shape_weight": {
            "0.0 (Off - Checkpoints Only)": 0.0,
            "0.25 (Light Waypoint Shaping)": 0.25,
            "0.5 (Standard Waypoint Shaping)": 0.5,
            "1.0 (Continuous - Full Segment Weight)": 1.0,
        },
        "time_penalty": {
            "0.0 (None)": 0.0,
            "0.001 (Standard - -0.06/sec)": 0.001,
            "0.002 (Urgent - -0.12/sec)": 0.002,
            "0.005 (Strict - -0.30/sec)": 0.005,
        },
        "max_idle_ticks": {
            "180 (~3 seconds)": 180,
            "300 (~5 seconds)": 300,
            "500 (~8.3 seconds - Default)": 500,
            "900 (~15 seconds)": 900,
        },
        "max_start_ticks": {
            "180 (~3 seconds)": 180,
            "300 (~5 seconds - Default)": 300,
        },
        "max_step_jump": {
            "1.5 (Strict Glitch Filter)": 1.5,
            "3.0 (Default)": 3.0,
            "5.0 (Permissive)": 5.0,
        },
        "progress_eps": {
            "0.005 (Sensitive)": 0.005,
            "0.01 (Default)": 0.01,
            "0.05 (Strict)": 0.05,
        },
    }

    def __init__(
        self,
        env,
        waypoints: TrackWaypoints | None = None,
        *,
        lap_reward: float = 10.0,
        shape_weight: float = 0.5,
        time_penalty: float = 0.001,
        max_idle_ticks: int = 500,
        max_start_ticks: int = 300,
        max_step_jump: float = 3.0,
        progress_eps: float = 0.01,
    ):
        super().__init__(env)
        if waypoints is None:
            targets = load_ai_targets(cfg.BASE_DIR.parent / "data/SuperMarioKart-Snes/rom.sfc")
            waypoints = TrackWaypoints(targets)

        self.waypoints = waypoints
        self.lap_reward = lap_reward
        self.shape_weight = shape_weight
        self.time_penalty = time_penalty
        self.max_idle_ticks = max_idle_ticks      # steps without new best progress before truncating
        self.max_start_ticks = max_start_ticks    # give up waiting for the race start after this many steps
        self.max_step_jump = max_step_jump        # clips Lakitu respawns / lap-counter glitches, in segments
        self.progress_eps = progress_eps          # minimum gain (in segments) that counts as progress
        self._reset_state()

    def _reset_state(self):
        self._prev_phi = None
        self._best_phi = None
        self._idle_ticks = 0
        self._start_wait = 0
        self._started = False

    def _potential(self, info):
        """(phi, n_checkpoints) or (None, None) while the game reports no checkpoint data."""
        n = info.get("totalCheckpoints", 0)
        if n < 1:
            return None, None
        cp = info["current_checkpoint"]
        phi = info["lap"] * n + cp
        if self.shape_weight > 0.0:
            course = info["course"]
            if self.waypoints.has_course(course):
                tx, ty = self.waypoints.target(course, cp)
                px, py = self.waypoints.target(course, cp, ahead=-1)
                segment = max(math.hypot(tx - px, ty - py), 1.0)
                dist = math.hypot(tx - info["kart1_X"], ty - info["kart1_Y"])
                phi += self.shape_weight * min(max(1.0 - dist / segment, 0.0), 1.0)
        return phi, n

    def reset(self, **kwargs):
        self._reset_state()
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)  # env reward is discarded on purpose

        # The idle timer and time penalty wait for the start-of-race countdown.
        if not self._started:
            self._start_wait += 1
            self._started = info["kart1_speed"] != 0 or self._start_wait >= self.max_start_ticks

        reward = -self.time_penalty if self._started else 0.0

        phi, n = self._potential(info)
        if phi is not None:
            if self._prev_phi is None:                        # first valid step is the baseline
                self._prev_phi = self._best_phi = phi
            else:
                delta = max(-self.max_step_jump, min(self.max_step_jump, phi - self._prev_phi))
                reward += delta * self.lap_reward / n
                self._prev_phi = phi
                if phi > self._best_phi + self.progress_eps:
                    self._best_phi = phi
                    self._idle_ticks = 0

        if self._started:
            self._idle_ticks += 1
        if self._idle_ticks >= self.max_idle_ticks:
            truncated = True
            info["TimeLimit.truncated"] = not terminated  # SB3 derives this itself; harmless for custom PPO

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
