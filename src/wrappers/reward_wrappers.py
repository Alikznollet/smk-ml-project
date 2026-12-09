# wrappers/progress_reward_wrapper.py
import numpy as np
import gymnasium as gym
import src.config.config as cfg

from src.utils.track_geometry import TrackWaypoints
from src.utils.rom_tables import load_ai_targets

# Surface IDs grouped by physics category across all Super Mario Kart tracks.
WALL_SURFACES = frozenset({128, 130, 132})
HAZARD_SURFACES = frozenset({32, 34, 36, 38, 40})
SPINOUT_SURFACES = frozenset({24})
ROAD_SURFACES = frozenset({
    16, 18, 20, 22, 26, 28, 30,                 # jump pads, bumps, ? boxes, boosts, coins, start line
    64, 66, 68, 70, 72, 74, 76, 78, 80,         # road / track / bridge variants across all cups
})


class ProgressShapingRewardWrapper(gym.RewardWrapper):
    """
    Potential-based progress reward with *implicit* speed incentive.

    Core idea
    ---------
    reward_t = progress_reward * (Phi_t - Phi_{t-1})  -  small penalties

    Phi = continuous distance around the track measured in LAPS (checkpoint index
    plus fractional projection between consecutive waypoints, divided by the
    number of checkpoints). Consequences:

    * Track-agnostic: one full lap is worth `progress_reward` on every track,
      regardless of length or checkpoint count.
    * Speed is never rewarded directly. Going faster simply collects the same
      total lap reward in fewer ticks, which (with discount gamma < 1 and a tiny
      per-tick cost) makes fast driving better *only if it keeps making progress*.
    * Symmetric (backward motion is negative), so no oscillation / farming exploits.
    * Dense and smooth, unlike discrete checkpoint pulses, so credit assignment
      is easier and no hand-tuned "decay" window is needed.

    Anti-crash terms
    ----------------
    * Wall contact penalty (surface) plus a collision penalty proportional to a
      sudden speed loss, which is generic across tracks and catches bumps that
      the surface ID misses.
    * Stuck truncation carries a terminal penalty, so "drive into the wall and
      wait for the reset" is strictly worse than driving on. (Without this, a
      net-negative reward stream makes ending the episode attractive.)
    """

    CHOICES = {
        "progress_reward": {
            "5.0 (Low)": 5.0,
            "10.0 (Standard)": 10.0,
            "20.0 (High)": 20.0,
        },
        "tick_penalty": {
            "0.0 (Off)": 0.0,
            "0.0005 (Light - Default)": 0.0005,
            "0.001 (Standard)": 0.001,
            "0.0025 (High)": 0.0025,
        },
        "wall_penalty": {
            "0.01 (Light)": 0.01,
            "0.02 (Standard)": 0.02,
            "0.05 (Strict)": 0.05,
        },
        "offroad_penalty": {
            "0.005 (Light)": 0.005,
            "0.015 (Standard)": 0.015,
            "0.030 (Strict)": 0.030,
        },
        "offroad_progress_scale": {
            "1.0 (Off - Full Progress)": 1.0,
            "0.5 (Half Progress - Recommended)": 0.5,
            "0.25 (Quarter Progress)": 0.25,
        },
        "hazard_prox_tiles": {
            "1.0 (Tight)": 1.0,
            "1.5 (Standard - Recommended)": 1.5,
            "2.0 (Wide)": 2.0,
        },
        "hazard_prox_penalty": {
            "0.0 (Off)": 0.0,
            "0.01 (Light)": 0.01,
            "0.015 (Standard - Recommended)": 0.015,
            "0.025 (Strict)": 0.025,
        },
        "crash_penalty": {
            "0.25 (Light)": 0.25,
            "0.5 (Standard)": 0.5,
            "1.0 (Strict)": 1.0,
        },
        "stuck_penalty": {
            "0.5 (Light)": 0.5,
            "1.0 (Standard)": 1.0,
            "2.0 (Strict)": 2.0,
            "3.0 (Harsh)": 3.0,
        },
        "max_ticks_without_progress": {
            "180 (~3 seconds - Fast Reset)": 180,
            "360 (~6 seconds)": 360,
            "500 (~8.3 seconds)": 500,
        },
        "max_ticks_low_speed": {
            "60 (~1 second - Fast Reset)": 60,
            "120 (~2 seconds)": 120,
            "180 (~3 seconds)": 180,
        },
        "low_speed_threshold": {
            "100": 100.0,
            "150": 150.0,
            "200": 200.0,
            "220 (v8/v9)": 220.0,
        },
        "low_speed_penalty": {
            "0.0 (Off)": 0.0,
            "0.02 (Standard - Recommended)": 0.02,
            "0.04 (Strict)": 0.04,
            "0.06 (v8/v9)": 0.06,
        },
        "hop_penalty": {
            "0.0 (Off)": 0.0,
            "0.005 (Light - Recommended)": 0.005,
            "0.01 (Strict)": 0.01,
            "0.025 (Strong - All Ticks)": 0.025,
            "0.05 (Very Strong)": 0.05,
        },
        "gap_clear_bonus": {
            "0.0 (Off)": 0.0,
            "0.5 (Standard)": 0.5,
            "1.0 (Strong)": 1.0,
            "2.0 (Very Strong)": 2.0,
        },
        "offroad_hop_bonus": {
            "0.0 (Off)": 0.0,
            "0.15 (Light - Recommended)": 0.15,
            "0.25 (Strong)": 0.25,
        },
    }

    def __init__(
        self,
        env,
        progress_reward: float = 10.0,       # reward for one full lap of forward progress
        tick_penalty: float = 0.0005,        # tiny constant time cost (implicit speed pressure)
        wall_penalty: float = 0.02,          # per tick while touching a wall surface
        offroad_penalty: float = 0.005,      # per tick on sand / water / void (non-road, non-wall)
        offroad_progress_scale: float = 0.5, # scale positive progress when off-road (1.0 = off)
        hazard_prox_tiles: float = 1.5,      # warn when within N tiles of a wall/pit/lava/deep water
        hazard_prox_penalty: float = 0.015,  # max per-tick penalty right at the edge (0.0 = off)
        crash_penalty: float = 0.5,          # scaled by fraction of speed lost in one tick
        crash_speed_drop: float = 0.3,       # fraction of speed lost in one tick that counts as a crash
        crash_min_speed: float = 200.0,      # ignore "crashes" below this prior speed
        turned_around_penalty: float = 0.005,
        stuck_penalty: float = 1.0,          # terminal penalty when truncated/killed for stuck or bad surface
        max_ticks_without_progress: int = 360,
        max_ticks_low_speed: int = 120,
        low_speed_threshold: float = 150.0,
        low_speed_penalty: float = 0.02,
        hop_penalty: float = 0.005,
        gap_clear_bonus: float = 0.5,
        offroad_hop_bonus: float = 0.0,
        progress_epsilon: float = 1e-4,      # min new best progress (laps) to reset the stuck timer
    ):
        super().__init__(env)
        self.progress_reward = progress_reward
        self.tick_penalty = tick_penalty
        self.wall_penalty = wall_penalty
        self.offroad_penalty = offroad_penalty
        self.offroad_progress_scale = offroad_progress_scale
        self.hazard_prox_tiles = hazard_prox_tiles
        self.hazard_prox_penalty = hazard_prox_penalty
        self.crash_penalty = crash_penalty
        self.crash_speed_drop = crash_speed_drop
        self.crash_min_speed = crash_min_speed
        self.turned_around_penalty = turned_around_penalty
        self.stuck_penalty = stuck_penalty
        self.max_ticks_without_progress = max_ticks_without_progress
        self.max_ticks_low_speed = max_ticks_low_speed
        self.low_speed_threshold = low_speed_threshold
        self.low_speed_penalty = low_speed_penalty
        self.hop_penalty = hop_penalty
        self.gap_clear_bonus = gap_clear_bonus
        self.offroad_hop_bonus = offroad_hop_bonus
        self.progress_epsilon = progress_epsilon

        targets = load_ai_targets(cfg.BASE_DIR.parent / "data/SuperMarioKart-Snes/rom.sfc")
        self.waypoints = TrackWaypoints(targets)

        # Locate the inner TileMapRaycaster (if present) so we can read wall/hazard distances from obs.
        self._raycaster = None
        self._finish_lap = None
        self._hop_actions: set[int] = set()
        curr = self.env
        while curr is not None:
            ext = curr.__dict__.get("extractor")
            if ext is not None and getattr(ext, "raycaster", None) is not None:
                self._raycaster = ext.raycaster
            if self._finish_lap is None and "finish_lap" in curr.__dict__:
                self._finish_lap = float(curr.__dict__["finish_lap"])
            if not self._hop_actions and "_actions" in curr.__dict__:
                self._hop_actions = {
                    idx for idx, arr in enumerate(curr.__dict__["_actions"])
                    if len(arr) > 11 and arr[11] > 0
                }
            curr = curr.__dict__.get("env")

        self._reset_state()
    # ------------------------------------------------------------------ state
    def _reset_state(self):
        self.prev_progress = None
        self.cum_progress = 0.0
        self.best_progress = 0.0
        self.prev_speed = 0.0
        self.ticks_elapsed = 0
        self.ticks_since_progress = 0
        self.ticks_low_speed = 0
        self.race_started = False
        self._took_off_from_road = False
        self._cleared_hazard_in_air = False
        self._cleared_offroad_in_air = False
        self._last_gap_bonus_progress = -1.0
        self._last_offroad_hop_progress = -1.0

    # --------------------------------------------------------------- progress
    def _progress(self, info):
        course = info.get("course")
        if course is not None and self.waypoints.has_course(course):
            kx = info.get("kart1_X", 0.0) / 4.0
            ky = info.get("kart1_Y", 0.0) / 4.0
            h_rad = self.waypoints.heading_to_angle(info.get("kart1_direction", 0.0))
            _, _, arc_prog = self.waypoints.project(course, kx, ky, h_rad)
            return arc_prog, 1
        n = max(info.get("totalCheckpoints", 1), 1)
        base = info.get("lap", 0) * n + info.get("current_checkpoint", 0)
        return base / n, n

    # ------------------------------------------------------------------ gym
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._reset_state()
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)

        progress, n = self._progress(info)
        speed = float(info.get("kart1_speed", 0.0))
        surface = info.get("surface", 64)
        status = info.get("kart_status", 0)
        airborne = status == 2
        gap_close = (
            self._raycaster is not None
            and getattr(self._raycaster, "last_gap_ahead", 0.0) > 0.5
            and getattr(self._raycaster, "last_gap_dist", 1.0) * self._raycaster.max_tiles <= 4.0
        )
        offroad_cut_close = (
            self._raycaster is not None
            and getattr(self._raycaster, "last_offroad_cut_ahead", 0.0) > 0.5
            and getattr(self._raycaster, "last_offroad_cut_dist", 1.0) * self._raycaster.max_tiles <= 4.0
        )
        hop_useful = gap_close or offroad_cut_close

        # First frame: lock in the starting offset, no free reward.
        if self.prev_progress is None:
            self.prev_progress = progress
            self.prev_speed = speed
            info["progress_laps"] = 0.0
            return obs, 0.0, terminated, truncated, info

        # --- Progress (potential-based, symmetric; halve positive progress off-road) ---
        delta = (progress - self.prev_progress + 0.5) % 1.0 - 0.5
        if abs(delta) > 0.15:  # ignore Lakitu respawn / teleport jumps
            delta = 0.0
        if self._finish_lap is not None and self.cum_progress >= self._finish_lap + 0.1 and delta > 0:
            reward = 0.0
        elif delta > 0 and surface not in ROAD_SURFACES and not airborne:
            reward = self.progress_reward * delta * self.offroad_progress_scale
        else:
            reward = self.progress_reward * delta
        self.prev_progress = progress
        self.cum_progress += delta

        self.ticks_elapsed += 1
        if not self.race_started and (speed > 0 or self.ticks_elapsed >= 240):
            self.race_started = True

        # --- Stuck detection: separate wedged/stopped from coarse checkpoint gaps ---
        if self.cum_progress > self.best_progress + self.progress_epsilon:
            self.best_progress = self.cum_progress
            self.ticks_since_progress = 0
        elif self.race_started:
            self.ticks_since_progress += 1

        if self.race_started and speed < self.low_speed_threshold:
            self.ticks_low_speed += 1
        else:
            self.ticks_low_speed = 0

        stuck_timeout = (
            self.ticks_since_progress >= self.max_ticks_without_progress
            or self.ticks_low_speed >= self.max_ticks_low_speed
        )

        reported_progress = min(self.best_progress, self._finish_lap) if self._finish_lap is not None else self.best_progress
        info["progress_laps"] = float(reported_progress)

        # --- Small constant time cost ---
        reward -= self.tick_penalty

        # --- Anti bunny-hop tax (free when lining up a gap or off-road corner cut) ---
        if (
            self.hop_penalty > 0
            and self._hop_actions
            and int(action) in self._hop_actions
            and not hop_useful
        ):
            reward -= self.hop_penalty

        # --- Surface penalties (don't penalize hazard/off-road while airborne) ---
        if (
            surface in WALL_SURFACES
            or surface in SPINOUT_SURFACES
            or status in (4, 6, 8)
            or (surface in HAZARD_SURFACES and not airborne)
        ):
            reward -= self.wall_penalty
        elif surface not in ROAD_SURFACES and not airborne:
            reward -= self.offroad_penalty

        # --- One-time reward for cleanly hopping a hazard gap or off-road apex back onto road ---
        if self.gap_clear_bonus > 0 or self.offroad_hop_bonus > 0:
            if airborne:
                if surface in HAZARD_SURFACES:
                    self._cleared_hazard_in_air = True
                elif (
                    surface not in ROAD_SURFACES
                    and surface not in WALL_SURFACES
                    and surface not in SPINOUT_SURFACES
                ):
                    self._cleared_offroad_in_air = True
            else:
                landed_clean = surface in ROAD_SURFACES and status == 0
                if (
                    self.gap_clear_bonus > 0
                    and self._cleared_hazard_in_air
                    and landed_clean
                    and self.cum_progress > self._last_gap_bonus_progress + 0.02
                ):
                    reward += self.gap_clear_bonus
                    self._last_gap_bonus_progress = self.cum_progress
                elif (
                    self.offroad_hop_bonus > 0
                    and self._took_off_from_road
                    and self._cleared_offroad_in_air
                    and landed_clean
                    and self.cum_progress > self._last_offroad_hop_progress + 0.03
                ):
                    reward += self.offroad_hop_bonus
                    self._last_offroad_hop_progress = self.cum_progress

                self._cleared_hazard_in_air = False
                self._cleared_offroad_in_air = False
                self._took_off_from_road = landed_clean

        # --- Cliff / wall / deep-water proximity bumper (pause at jumpable gap lip) ---
        if (
            self._raycaster is not None
            and self.hazard_prox_penalty > 0
            and self.hazard_prox_tiles > 0
            and not gap_close
        ):
            wall_rays = getattr(self._raycaster, "last_hazard_dists", None)
            if wall_rays is None:
                wall_rays = getattr(self._raycaster, "last_danger_dists", None)
            if wall_rays is None:
                ray_vec = obs["ram"] if isinstance(obs, dict) and "ram" in obs else obs
                if isinstance(ray_vec, np.ndarray) and ray_vec.ndim == 1 and ray_vec.size >= self._raycaster.n_rays:
                    wall_rays = ray_vec[-self._raycaster.n_rays:]
            if wall_rays is not None and wall_rays.size > 0:
                inner = wall_rays[2:-2] if wall_rays.size >= 5 else wall_rays
                min_wall_tiles = float(inner.min()) * self._raycaster.max_tiles
                if min_wall_tiles < self.hazard_prox_tiles:
                    reward -= self.hazard_prox_penalty * (1.0 - min_wall_tiles / self.hazard_prox_tiles)
        if self.race_started and speed < self.low_speed_threshold:
            reward -= self.low_speed_penalty

        if info.get("isTurnedAround", 0) > 0:
            reward -= self.turned_around_penalty

        # --- Collision: sudden speed loss (generic, works on every track) ---
        if self.prev_speed > self.crash_min_speed:
            drop = (self.prev_speed - speed) / self.prev_speed
            if drop > self.crash_speed_drop:
                reward -= self.crash_penalty * drop
        self.prev_speed = speed

        # --- Stuck / bad-surface terminal penalty ---
        if stuck_timeout:
            truncated = True
            info["TimeLimit.truncated"] = not terminated
            info["termination_reason"] = info.get("termination_reason") or "stuck"
            reward -= self.stuck_penalty
        elif terminated and info.get("termination_reason") == "repeated_bad_surface":
            reward -= self.stuck_penalty

        return obs, reward, terminated, truncated, info
