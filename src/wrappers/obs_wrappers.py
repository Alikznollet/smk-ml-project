# wrappers/observation_wrappers.py
import math
import warnings
import ast

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

import src.config.config as cfg

from src.utils.rom_tables import load_ai_targets
from src.utils.track_geometry import TrackWaypoints
from src.utils.bev_minimap import DualScaleTileMapBEV, TileMapBEV

class RamFeatureExtractor:
    """RAM variables + ROM waypoints -> one float32 feature vector in [-1, 1].

    Plain class (not a wrapper), so any wrapper can share it and the ROM is parsed once.

    Layout:  scalars | surface one-hot (+ "other") | sin, cos of heading |
             (sin, cos, distance) per lookahead waypoint | waypoint-valid flag
    """

    # variable -> value that maps to 1.0. Zero-centred, so a signed speed keeps its sign.
    SCALARS = {"kart1_speed": 1200.0, "item_box": 15.0, "coins": 10.0, "isTurnedAround": 1.0}
    # Known surface ids from the current integration; unknown values use the "other" slot.
    # Keep this tuple in sync with termination_wrappers.py and reward_wrappers.py.
    SURFACES = (64, 84, 128, 40, 32, 34)
    REQUIRED = ("surface", "kart1_direction", "kart1_X", "kart1_Y", "course", "current_checkpoint")

    def __init__(self, waypoints: TrackWaypoints, n_lookahead: int = 2, dist_cap: float = 256.0):
        self.waypoints = waypoints
        self.n_lookahead = n_lookahead
        self.dist_cap = dist_cap  # distances beyond this (in kart-position units) all read as 1.0
        self.size = len(self.SCALARS) + len(self.SURFACES) + 1 + 2 + 3 * n_lookahead + 1
        self.space = spaces.Box(low=-1.0, high=1.0, shape=(self.size,), dtype=np.float32)
        self._keys_checked = False
        self._courses_checked = set()

    def _check_keys(self, info):
        missing = [k for k in (*self.SCALARS, *self.REQUIRED) if k not in info]
        if missing:
            raise KeyError(f"RAM variables missing from data.json / lookup_all(): {missing}")
        self._keys_checked = True

    def _check_course(self, course, info):
        """One-off sanity check: the game's checkpoint count should match the ROM waypoint count."""
        self._courses_checked.add(course)
        total = info.get("totalCheckpoints")
        if total is not None and self.waypoints.has_course(course) and self.waypoints.count(course) != total:
            return # Ignore the check for now, probably a battle course thhat is offending.
            warnings.warn(
                f"course {course}: ROM has {self.waypoints.count(course)} AI targets but the game reports "
                f"totalCheckpoints={total}. If this is wrong for every course, current_checkpoint probably "
                f"doesn't index the AI targets, or the target record size is off."
            )

    def __call__(self, info) -> np.ndarray:
        if not self._keys_checked:
            self._check_keys(info)

        features = [float(np.clip(info[name] / scale, -1.0, 1.0)) for name, scale in self.SCALARS.items()]

        surface = info["surface"]
        features += [float(surface == s) for s in self.SURFACES]
        features.append(float(surface not in self.SURFACES))

        heading = info["kart1_direction"]
        theta = heading / 256.0 * 2.0 * math.pi  # continuous at the 255 -> 0 wrap
        features += [math.sin(theta), math.cos(theta)]

        course = info["course"]
        kx, ky = info["kart1_X"] / 4.0, info["kart1_Y"] / 4.0 # We divide by 4 because the position is stored as "sub-pixels"
        valid = self.waypoints.has_course(course)
        if valid and course not in self._courses_checked:
            self._check_course(course, info)
        seg_idx = (
            self.waypoints.project(course, kx, ky, self.waypoints.heading_to_angle(heading))[0]
            if (valid and self.n_lookahead > 0)
            else 0
        )

        for i in range(self.n_lookahead):
            if valid:
                tx, ty = self.waypoints.target(course, seg_idx, ahead=i)
                rel = self.waypoints.relative_angle(kx, ky, heading, tx, ty)
                dist = min(math.hypot(tx - kx, ty - ky), self.dist_cap) / self.dist_cap
                features += [math.sin(rel), math.cos(rel), dist]
            else:
                features += [0.0, 0.0, 0.0]
        features.append(1.0 if valid else 0.0)

        return np.asarray(features, dtype=np.float32)


def make_ram_extractor(rom_path=None, *, n_lookahead: int = 2, dist_cap: float = 256.0,
                       **waypoint_kwargs) -> RamFeatureExtractor:
    """Build an extractor from the ROM. waypoint_kwargs go to TrackWaypoints (scale, index_offset, ...)."""
    targets = load_ai_targets(rom_path)
    return RamFeatureExtractor(TrackWaypoints(targets, **waypoint_kwargs), n_lookahead, dist_cap)

class ImagePreprocessor:
    """Crop -> grayscale -> resize for an (H, W, 3) uint8 frame. Output stays (h, w, 1) uint8.
 
    Plain class (not a wrapper) so the image-only and hybrid wrappers share it.
 
    size       (width, height) of the output. (84, 84) is the usual PPO default.
    grayscale  False keeps 3 colour channels (worth testing if image-only: sand vs road can look alike in gray).
    crop       (top, bottom, left, right) pixels to cut off the ORIGINAL frame before resizing, e.g. the HUD/sky.
               Look at a real frame before choosing; None keeps everything.
    """
 
    def __init__(self, in_space, size=(84, 84), grayscale=True, crop=None):
        if isinstance(crop, str):
            crop = None if crop.startswith("None") else ast.literal_eval(crop)
        if isinstance(size, str):
            size = None if size.startswith("None") else ast.literal_eval(size)
        if not (isinstance(in_space, spaces.Box) and in_space.dtype == np.uint8 and len(in_space.shape) == 3):
            raise ValueError(f"ImagePreprocessor needs a uint8 (H, W, C) Box, got {in_space}")
        h, w, c = in_space.shape
        top, bottom, left, right = crop or (0, 0, 0, 0)
        if top + bottom >= h or left + right >= w or min(top, bottom, left, right) < 0:
            raise ValueError(f"crop {crop} doesn't fit a {w}x{h} frame")
        if grayscale and c != 3:
            raise ValueError(f"grayscale needs a 3-channel frame, got {c} channels")
        self.size, self.grayscale = tuple(size), grayscale
        self._rows = slice(top, h - bottom)
        self._cols = slice(left, w - right)
        out_c = 1 if grayscale else c
        self.space = spaces.Box(low=0, high=255, shape=(self.size[1], self.size[0], out_c), dtype=np.uint8)
 
    def __call__(self, frame: np.ndarray) -> np.ndarray:
        frame = frame[self._rows, self._cols]
        if self.grayscale:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)  # INTER_AREA = best for shrinking
        return frame.reshape(self.space.shape)  # cv2 drops the channel axis for 1-channel images


class RetroImageObservationWrapper(gym.ObservationWrapper):
    """Preprocessed image (crop / grayscale / resize). Pass size=None to keep the raw frame."""

    CHOICES = {
        "size": {
            "84x84 (PPO Standard)": (84, 84),
            "64x64 (Fast)": (64, 64),
            "128x128 (High Res)": (128, 128),
            "Raw Frame (No Resize)": None,
        },
        "crop": {
            "None (Full Frame)": None,
            "Bottom Screen Only / Split-Screen Crop (112, 0, 0, 0)": (112, 0, 0, 0),
            "Trim HUD & Bottom Map (20, 112, 0, 0)": (20, 112, 0, 0),
        },
    }

    def __init__(self, env, size=(84, 84), grayscale: bool = True, crop=None):
        super().__init__(env)
        # Note: JSON serializes tuples as lists, so ImagePreprocessor already converts `tuple(size)`
        self.preprocess = None if size is None else ImagePreprocessor(env.observation_space, size, grayscale, crop)
        if self.preprocess:
            self.observation_space = self.preprocess.space

    def observation(self, obs):
        return self.preprocess(obs) if self.preprocess else obs


class NormalizedRamObservationWrapper(gym.ObservationWrapper):
    """Normalized RAM + ROM waypoint features"""

    CHOICES = {
        "n_lookahead": [1, 2, 3, 4, 5],
        "dist_cap": [128.0, 256.0, 512.0],
    }

    def __init__(self, env, n_lookahead: int = 2, dist_cap: float = 256.0, **extractor_kwargs):
        super().__init__(env)
        self.extractor = make_ram_extractor(
            cfg.BASE_DIR.parent / "data/SuperMarioKart-Snes/rom.sfc",
            n_lookahead=n_lookahead,
            dist_cap=dist_cap,
            **extractor_kwargs,
        )
        self.observation_space = self.extractor.space

    def observation(self, obs):
        return self.extractor(self.env.unwrapped.data.lookup_all())


class HybridImageRamWrapper(gym.ObservationWrapper):
    """Hybrid Image & Normalized RAM"""

    CHOICES = {
        **RetroImageObservationWrapper.CHOICES,
        **NormalizedRamObservationWrapper.CHOICES,
    }

    def __init__(
        self,
        env,
        size=(84, 84),
        grayscale: bool = True,
        crop=None,
        n_lookahead: int = 2,
        dist_cap: float = 256.0,
        **extractor_kwargs,
    ):
        super().__init__(env)
        self.preprocess = ImagePreprocessor(env.observation_space, size=size, grayscale=grayscale, crop=crop)
        self.extractor = make_ram_extractor(
            cfg.BASE_DIR.parent / "data/SuperMarioKart-Snes/rom.sfc",
            n_lookahead=n_lookahead,
            dist_cap=dist_cap,
            **extractor_kwargs,
        )
        self.observation_space = spaces.Dict({
            "image": self.preprocess.space,
            "ram": self.extractor.space,
        })

    def observation(self, obs):
        return {"image": self.preprocess(obs), "ram": self.extractor(self.env.unwrapped.data.lookup_all())}

# ---------------------------------------------------------------------------
# V2 Observation Features: optional heading drop, curvature, log-dist, RAM rays
# ---------------------------------------------------------------------------

# Physics bytes from data/SuperMarioKart-Snes/Notes.txt
ROAD_PHYSICS_BYTES = frozenset({
    0x10, 0x12, 0x14, 0x16, 0x1A, 0x1C, 0x1E,              # pads, bumps, boxes, coins, start line
    0x40, 0x42, 0x44, 0x46, 0x48, 0x4A, 0x4C, 0x4E, 0x50,  # road / bridge / track variants
})
SOLID_WALL_PHYSICS_BYTES = frozenset({
    0x80, 0x82, 0x84,                                       # wall, ghost border, ice blocks
})
HAZARD_PHYSICS_BYTES = frozenset({
    0x20, 0x22, 0x24, 0x26, 0x28,                           # pit, deep water, lava, OOB grass, void
})
WALL_PHYSICS_BYTES = SOLID_WALL_PHYSICS_BYTES | HAZARD_PHYSICS_BYTES
JUMP_PHYSICS_BYTES = frozenset({0x10})                      # Verify exact jump-bar byte in Notes.txt


class TileMapRaycaster:
    """Vectorized raycaster over the SNES WRAM 128x128 tile map ($7F:0000 -> 0x12800 in stable-retro) and physics LUT (0xB00)."""

    MAP_ADDR = 0x12800
    MAP_SIZE = 128
    PHYSICS_LUT_ADDR = 0xB00

    def __init__(
        self,
        n_rays: int = 7,
        fov_deg: float = 120.0,
        max_tiles: int = 32,
        step_tiles: float = 0.5,
        ray_layout: str = "uniform",
        jump_clear_tiles: float = 10.0,
        split_hazards: bool = False,
    ):
        self.n_rays = int(n_rays)
        self.max_tiles = float(max_tiles)
        self.step_tiles = float(step_tiles)
        self.ray_layout = ray_layout
        self.jump_clear_tiles = float(jump_clear_tiles)
        self.split_hazards = bool(split_hazards)
        self.n_channels = 4 if self.split_hazards else 2
        self.last_danger_dists: np.ndarray | None = None
        self.last_hazard_dists: np.ndarray | None = None
        self._jump_clear_steps = max(1, int(round(self.jump_clear_tiles / self.step_tiles)))

        half_fov = math.radians(fov_deg) * 0.5
        if self.n_rays <= 1:
            self._ray_angles = np.array([0.0], dtype=np.float32)
        elif ray_layout == "forward_clustered":
            u = np.linspace(-1.0, 1.0, self.n_rays, dtype=np.float32)
            self._ray_angles = (np.sign(u) * (np.abs(u) ** 1.6) * half_fov).astype(np.float32)
        else:
            self._ray_angles = np.linspace(-half_fov, half_fov, self.n_rays, dtype=np.float32)

        self._steps = np.arange(self.step_tiles, self.max_tiles + 1e-6, self.step_tiles, dtype=np.float32)

        # Precompute 256-entry boolean masks for fast physics classification.
        self._road_mask = np.array([i in ROAD_PHYSICS_BYTES for i in range(256)], dtype=bool)
        self._solid_wall_mask = np.array([i in SOLID_WALL_PHYSICS_BYTES for i in range(256)], dtype=bool)
        self._hazard_mask = np.array([i in HAZARD_PHYSICS_BYTES for i in range(256)], dtype=bool)
        self._jump_mask = np.array([i in JUMP_PHYSICS_BYTES for i in range(256)], dtype=bool)

        self._cached_course: int | None = None
        self._is_road_map: np.ndarray | None = None
        self._is_solid_wall_map: np.ndarray | None = None
        self._is_hazard_map: np.ndarray | None = None
        self._is_jump_map: np.ndarray | None = None
        self._warned_ram_size = False
        self._airborne_ticks = 0
        self.max_gap_tiles = 4.0
        self._max_gap_steps = max(1, int(round(self.max_gap_tiles / self.step_tiles)))
        self._gap_ray_indices = np.where(np.abs(self._ray_angles) <= math.radians(22.0))[0]
        if self._gap_ray_indices.size == 0:
            self._gap_ray_indices = np.array([self.n_rays // 2], dtype=np.int64)
        self.last_gap_ahead: float = 0.0
        self.last_gap_dist: float = 1.0
        self.last_offroad_cut_ahead: float = 0.0
        self.last_offroad_cut_dist: float = 1.0

    def reset(self) -> None:
        self._airborne_ticks = 0
        self.last_gap_ahead = 0.0
        self.last_gap_dist = 1.0
        self.last_offroad_cut_ahead = 0.0
        self.last_offroad_cut_dist = 1.0

    def _update_cache(self, course: int, ram: np.ndarray) -> bool:
        if self._cached_course == course and self._is_road_map is not None:
            return True
        if ram.size < self.MAP_ADDR + self.MAP_SIZE * self.MAP_SIZE:
            if not self._warned_ram_size:
                warnings.warn(f"RAM buffer too small ({ram.size} bytes) to read 0x10000 tile map.")
                self._warned_ram_size = True
            return False

        tile_map = ram[self.MAP_ADDR : self.MAP_ADDR + self.MAP_SIZE * self.MAP_SIZE].reshape(
            self.MAP_SIZE, self.MAP_SIZE
        )
        phys_lut = ram[self.PHYSICS_LUT_ADDR : self.PHYSICS_LUT_ADDR + 256]
        phys_map = phys_lut[tile_map]

        self._is_road_map = self._road_mask[phys_map]
        self._is_solid_wall_map = self._solid_wall_mask[phys_map]
        self._is_hazard_map = self._hazard_mask[phys_map]
        self._is_jump_map = self._jump_mask[phys_map]
        self._cached_course = course
        return True

    def cast(
        self,
        course: int,
        ram: np.ndarray,
        kx: float,
        ky: float,
        heading_rad: float,
        airborne_now: bool = False,
    ) -> np.ndarray:
        """Return n_channels * n_rays floats in [0, 1]."""
        if not self._update_cache(course, ram):
            self.last_danger_dists = None
            self.last_gap_ahead = 0.0
            self.last_gap_dist = 1.0
            return np.zeros(self.n_channels * self.n_rays, dtype=np.float32)

        # kart1_X/4 and kart1_Y/4 are in pixels; each tile is 8x8 pixels.
        tx0, ty0 = kx / 8.0, ky / 8.0
        angles = heading_rad + self._ray_angles  # (R,)
        xs = np.rint(tx0 + np.outer(np.cos(angles), self._steps)).astype(np.int32)  # (R, S)
        ys = np.rint(ty0 + np.outer(np.sin(angles), self._steps)).astype(np.int32)  # (R, S)

        oob = (xs < 0) | (xs >= self.MAP_SIZE) | (ys < 0) | (ys >= self.MAP_SIZE)
        xs_c = np.clip(xs, 0, self.MAP_SIZE - 1)
        ys_c = np.clip(ys, 0, self.MAP_SIZE - 1)

        # Mark steps within `jump_clear_tiles` after crossing a jump bar as airborne.
        # Note: obs_wrapper runs inside SkipFrame (60Hz), so 36 ticks ≈ 0.6s of flight.
        jump_hit = (~oob) & self._is_jump_map[ys_c, xs_c]
        tx0_i = int(np.clip(round(tx0), 0, self.MAP_SIZE - 1))
        ty0_i = int(np.clip(round(ty0), 0, self.MAP_SIZE - 1))
        if self._is_jump_map[ty0_i, tx0_i]:
            self._airborne_ticks = 36
        elif self._airborne_ticks > 0:
            self._airborne_ticks -= 1
        if self._airborne_ticks > 0:
            jump_hit[:, 0] = True

        cs = np.cumsum(jump_hit.astype(np.int32), axis=1)
        k = self._jump_clear_steps
        if k < cs.shape[1]:
            window_count = cs.copy()
            window_count[:, k:] -= cs[:, :-k]
        else:
            window_count = cs
        airborne = window_count > 0

        is_hazard = self._is_hazard_map[ys_c, xs_c]
        is_solid_wall = self._is_solid_wall_map[ys_c, xs_c]
        cleared_hazard = airborne & is_hazard

        non_road_hit = oob | ((~self._is_road_map[ys_c, xs_c]) & (~airborne))
        solid_wall_hit = oob | (is_solid_wall & (~airborne))
        hazard_hit = oob | (is_hazard & (~airborne))

        n_steps = self._steps.size
        non_road_idx = np.where(non_road_hit.any(axis=1), non_road_hit.argmax(axis=1), n_steps)
        solid_wall_idx = np.where(solid_wall_hit.any(axis=1), solid_wall_hit.argmax(axis=1), n_steps)
        hazard_idx = np.where(hazard_hit.any(axis=1), hazard_hit.argmax(axis=1), n_steps)

        danger_idx = np.minimum(solid_wall_idx, hazard_idx)
        non_road_dist = (non_road_idx * self.step_tiles) / self.max_tiles
        danger_dist = (danger_idx * self.step_tiles) / self.max_tiles
        hazard_dist = (hazard_idx * self.step_tiles) / self.max_tiles

        # When split_hazards=True, only warn on fatal hazards (pits/water/lava), not solid walls.
        self.last_danger_dists = danger_dist.astype(np.float32)
        self.last_hazard_dists = hazard_dist.astype(np.float32)

        # Generalist jumpable-gap detector across the forward ±22° fan (<= max_gap_tiles -> road).
        gap_ahead = 0.0
        gap_dist = 1.0
        cut_ahead = 0.0
        cut_dist = 1.0

        for r in self._gap_ray_indices:
            h_idx = int(hazard_idx[r])
            w_idx = int(solid_wall_idx[r])
            nr_idx = int(non_road_idx[r])

            # 1. Fatal hazard gap (water/void/lava -> road)
            if h_idx < n_steps and h_idx < w_idx:
                scan_end = min(h_idx + self._max_gap_steps + 1, n_steps)
                for s in range(h_idx + 1, scan_end):
                    if oob[r, s] or is_solid_wall[r, s]:
                        break
                    if self._is_road_map[ys_c[r, s], xs_c[r, s]]:
                        d = float((h_idx * self.step_tiles) / self.max_tiles)
                        if gap_ahead == 0.0 or d < gap_dist:
                            gap_ahead = 1.0
                            gap_dist = d
                        break

            # 2. Off-road corner-cut strip (grass/dirt/sand -> road, no wall/hazard in between)
            if nr_idx < n_steps and nr_idx < w_idx and nr_idx < h_idx:
                scan_end = min(nr_idx + self._max_gap_steps + 1, n_steps)
                for s in range(nr_idx + 1, scan_end):
                    if oob[r, s] or is_solid_wall[r, s] or is_hazard[r, s]:
                        break
                    if self._is_road_map[ys_c[r, s], xs_c[r, s]]:
                        d = float((nr_idx * self.step_tiles) / self.max_tiles)
                        if cut_ahead == 0.0 or d < cut_dist:
                            cut_ahead = 1.0
                            cut_dist = d
                        break

        self.last_gap_ahead = gap_ahead
        self.last_gap_dist = gap_dist
        self.last_offroad_cut_ahead = cut_ahead
        self.last_offroad_cut_dist = cut_dist

        if not self.split_hazards:
            return np.concatenate([non_road_dist, danger_dist]).astype(np.float32)

        jump_idx = np.where(jump_hit.any(axis=1), jump_hit.argmax(axis=1), n_steps)
        jump_idx = np.where(jump_idx < solid_wall_idx, jump_idx, n_steps)

        solid_wall_dist = (solid_wall_idx * self.step_tiles) / self.max_tiles
        jump_dist = (jump_idx * self.step_tiles) / self.max_tiles
        return np.concatenate([non_road_dist, solid_wall_dist, hazard_dist, jump_dist]).astype(np.float32)

class RamFeatureExtractorV2(RamFeatureExtractor):
    """RAM + ROM waypoints V2 with optional heading drop, velocity/slip, curvature, log-distance, and WRAM rays."""

    def __init__(
        self,
        waypoints: TrackWaypoints,
        n_lookahead: int = 3,
        dist_cap: float = 256.0,
        include_heading: bool = False,
        include_curvature: bool = True,
        log_distance: bool = True,
        include_rays: bool = True,
        n_rays: int = 7,
        ray_fov_deg: float = 120.0,
        ray_max_tiles: int = 32,
        ray_layout: str = "uniform",
        include_velocity: bool = False,
        include_gap_sensor: bool = False,
        split_hazards: bool = False,
    ):
        self.waypoints = waypoints
        self.n_lookahead = n_lookahead
        self.dist_cap = dist_cap
        self.include_heading = include_heading
        self.include_curvature = include_curvature
        self.log_distance = log_distance
        self.include_rays = include_rays
        self.include_velocity = include_velocity
        self.include_gap_sensor = include_gap_sensor
        self._prev_pos: tuple[float, float] | None = None
        self._prev_heading: float | None = None

        self.raycaster = (
            TileMapRaycaster(
                n_rays=n_rays,
                fov_deg=ray_fov_deg,
                max_tiles=ray_max_tiles,
                ray_layout=ray_layout,
                split_hazards=split_hazards,
            )
            if include_rays
            else None
        )

        heading_dims = 2 if include_heading else 0
        vel_dims = 3 if include_velocity else 0
        gap_dims = 3 if include_gap_sensor else 0
        per_wp_dims = 6 if include_curvature else 3
        ray_dims = (self.raycaster.n_channels * n_rays) if self.raycaster is not None else 0

        # 4 track-agnostic surface flags: [is_road, is_offroad, is_wall, is_hazard]
        surface_dims = 4
        self.size = (
            len(self.SCALARS)
            + surface_dims
            + vel_dims
            + heading_dims
            + per_wp_dims * n_lookahead
            + 1
            + ray_dims
            + gap_dims
        )
        self.space = spaces.Box(low=-1.0, high=1.0, shape=(self.size,), dtype=np.float32)
        self._keys_checked = False
        self._courses_checked = set()

    def reset(self):
        self._prev_pos = None
        self._prev_heading = None
        if self.raycaster is not None:
            self.raycaster.reset()

    def _norm_dist(self, dist: float) -> float:
        d = min(dist, self.dist_cap)
        if self.log_distance:
            return math.log1p(d) / math.log1p(self.dist_cap)
        return d / self.dist_cap

    def __call__(self, info, ram: np.ndarray | None = None) -> np.ndarray:
        if not self._keys_checked:
            self._check_keys(info)

        features = [float(np.clip(info[name] / scale, -1.0, 1.0)) for name, scale in self.SCALARS.items()]

        surface = info["surface"]
        is_road = float(surface in ROAD_PHYSICS_BYTES)
        is_wall = float(surface in SOLID_WALL_PHYSICS_BYTES)
        is_hazard = float(surface in (HAZARD_PHYSICS_BYTES | {0x18}))
        is_offroad = float(not (is_road or is_wall or is_hazard))
        features += [is_road, is_offroad, is_wall, is_hazard]

        heading = info["kart1_direction"]
        course = info["course"]
        kx, ky = info["kart1_X"] / 4.0, info["kart1_Y"] / 4.0
        valid = self.waypoints.has_course(course)
        if valid and course not in self._courses_checked:
            self._check_course(course, info)
        seg_idx = (
            self.waypoints.project(course, kx, ky, self.waypoints.heading_to_angle(heading))[0]
            if (valid and self.n_lookahead > 0)
            else 0
        )

        if self.include_velocity:
            heading_rad = self.waypoints.heading_to_angle(heading)
            ch, sh = math.cos(heading_rad), math.sin(heading_rad)
            if "kart1_vx" in info and "kart1_vy" in info:
                vx = float(info["kart1_vx"]) / 1000.0
                vy = float(info["kart1_vy"]) / 1000.0
                v_fwd = float(np.clip(vx * ch + vy * sh, -1.0, 1.0))
                v_lat = float(np.clip(-vx * sh + vy * ch, -1.0, 1.0))
                yaw_rate = float(np.clip(float(info.get("kart1_slip", 0.0)) / 16500.0, -1.0, 1.0))
            elif self._prev_pos is None or self._prev_heading is None:
                v_fwd, v_lat, yaw_rate = 0.0, 0.0, 0.0
            else:
                dx = kx - self._prev_pos[0]
                dy = ky - self._prev_pos[1]
                if math.hypot(dx, dy) > 64.0:
                    v_fwd, v_lat, yaw_rate = 0.0, 0.0, 0.0
                else:
                    v_fwd = float(np.clip((dx * ch + dy * sh) / 3.0, -1.0, 1.0))
                    v_lat = float(np.clip((-dx * sh + dy * ch) / 3.0, -1.0, 1.0))
                    dh = ((heading - self._prev_heading + 128) % 256) - 128
                    yaw_rate = float(np.clip(dh / 8.0, -1.0, 1.0))
            self._prev_pos = (kx, ky)
            self._prev_heading = heading
            features += [v_fwd, v_lat, yaw_rate]

        if self.include_heading:
            theta = heading / 256.0 * 2.0 * math.pi
            features += [math.sin(theta), math.cos(theta)]

        for i in range(self.n_lookahead):
            if valid:
                ahead = i + 1  # strictly forward waypoints (1, 2, 3, ...)
                tx, ty = self.waypoints.target(course, seg_idx, ahead=ahead)
                rel = self.waypoints.relative_angle(kx, ky, heading, tx, ty)
                dist = self._norm_dist(math.hypot(tx - kx, ty - ky))
                features += [math.sin(rel), math.cos(rel), dist]

                if self.include_curvature:
                    px, py = self.waypoints.target(course, seg_idx, ahead=ahead - 1)
                    nx, ny = self.waypoints.target(course, seg_idx, ahead=ahead + 1)
                    a1 = math.atan2(ty - py, tx - px)
                    a2 = math.atan2(ny - ty, nx - tx)
                    turn = (a2 - a1 + math.pi) % (2.0 * math.pi) - math.pi
                    seg_len = self._norm_dist(math.hypot(nx - tx, ny - ty))
                    features += [math.sin(turn), math.cos(turn), seg_len]
            else:
                features += [0.0] * (6 if self.include_curvature else 3)

        features.append(1.0 if valid else 0.0)

        airborne_now = info.get("kart_status", 0) == 2

        if self.include_rays:
            if ram is not None:
                heading_rad = self.waypoints.heading_to_angle(heading)
                rays = self.raycaster.cast(
                    course, ram, kx, ky, heading_rad, airborne_now=airborne_now
                )
                features.extend(rays.tolist())
            else:
                features.extend([0.0] * (self.raycaster.n_channels * self.raycaster.n_rays))

        if self.include_gap_sensor:
            norm_z = float(np.clip(float(info.get("kart1_Z", 0)) / 1000.0, 0.0, 1.0))
            if self.raycaster is not None:
                features += [norm_z, self.raycaster.last_gap_ahead, self.raycaster.last_gap_dist]
            else:
                features += [norm_z, 0.0, 1.0]

        return np.asarray(features, dtype=np.float32)


def make_ram_extractor_v2(rom_path=None, **kwargs) -> RamFeatureExtractorV2:
    targets = load_ai_targets(rom_path)
    wp_keys = {"scale", "index_offset", "angle_sign", "angle_offset"}
    wp_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in wp_keys}
    return RamFeatureExtractorV2(TrackWaypoints(targets, **wp_kwargs), **kwargs)


class NormalizedRamObservationWrapperV2(gym.ObservationWrapper):
    """Normalized RAM V2 (curvature, velocity/slip, optional heading drop, WRAM tile-map rays)"""

    CHOICES = {
        "n_lookahead": [2, 3, 4, 5, 6],
        "dist_cap": [128.0, 256.0, 512.0],
        "n_rays": [5, 7, 9, 11],
        "ray_fov_deg": [90.0, 120.0, 150.0, 180.0],
        "ray_max_tiles": [16, 32, 48],
        "ray_layout": ["uniform", "forward_clustered"],
        "include_velocity": [False, True],
        "include_gap_sensor": [False, True],
    }

    def __init__(
        self,
        env,
        n_lookahead: int = 3,
        dist_cap: float = 256.0,
        include_heading: bool = False,
        include_curvature: bool = True,
        log_distance: bool = True,
        include_rays: bool = True,
        n_rays: int = 7,
        ray_fov_deg: float = 120.0,
        ray_max_tiles: int = 32,
        ray_layout: str = "uniform",
        include_velocity: bool = False,
        include_gap_sensor: bool = False,
        **extractor_kwargs,
    ):
        super().__init__(env)
        self.extractor = make_ram_extractor_v2(
            cfg.BASE_DIR.parent / "data/SuperMarioKart-Snes/rom.sfc",
            n_lookahead=n_lookahead,
            dist_cap=dist_cap,
            include_heading=include_heading,
            include_curvature=include_curvature,
            log_distance=log_distance,
            include_rays=include_rays,
            n_rays=n_rays,
            ray_fov_deg=ray_fov_deg,
            ray_max_tiles=ray_max_tiles,
            ray_layout=ray_layout,
            include_velocity=include_velocity,
            include_gap_sensor=include_gap_sensor,
            **extractor_kwargs,
        )
        self.observation_space = self.extractor.space

    def reset(self, **kwargs):
        self.extractor.reset()
        return super().reset(**kwargs)

    def observation(self, obs):
        base = self.env.unwrapped
        ram = base.get_ram() if self.extractor.include_rays else None
        return self.extractor(base.data.lookup_all(), ram=ram)


class HybridImageRamWrapperV2(gym.ObservationWrapper):
    """Hybrid Image & Normalized RAM V2 (with curvature, velocity/slip, and WRAM rays)"""

    CHOICES = {
        **RetroImageObservationWrapper.CHOICES,
        **NormalizedRamObservationWrapperV2.CHOICES,
    }

    def __init__(
        self,
        env,
        size=(84, 84),
        grayscale: bool = True,
        crop=None,
        n_lookahead: int = 3,
        dist_cap: float = 256.0,
        include_heading: bool = False,
        include_curvature: bool = True,
        log_distance: bool = True,
        include_rays: bool = True,
        n_rays: int = 7,
        ray_fov_deg: float = 120.0,
        ray_max_tiles: int = 32,
        ray_layout: str = "uniform",
        include_velocity: bool = False,
        **extractor_kwargs,
    ):
        super().__init__(env)
        self.preprocess = ImagePreprocessor(env.observation_space, size=size, grayscale=grayscale, crop=crop)
        self.extractor = make_ram_extractor_v2(
            cfg.BASE_DIR.parent / "data/SuperMarioKart-Snes/rom.sfc",
            n_lookahead=n_lookahead,
            dist_cap=dist_cap,
            include_heading=include_heading,
            include_curvature=include_curvature,
            log_distance=log_distance,
            include_rays=include_rays,
            n_rays=n_rays,
            ray_fov_deg=ray_fov_deg,
            ray_max_tiles=ray_max_tiles,
            ray_layout=ray_layout,
            include_velocity=include_velocity,
            **extractor_kwargs,
        )
        self.observation_space = spaces.Dict({
            "image": self.preprocess.space,
            "ram": self.extractor.space,
        })

    def reset(self, **kwargs):
        self.extractor.reset()
        return super().reset(**kwargs)

    def observation(self, obs):
        base = self.env.unwrapped
        ram = base.get_ram() if self.extractor.include_rays else None
        return {"image": self.preprocess(obs), "ram": self.extractor(base.data.lookup_all(), ram=ram)}

class NormalizedRamObservationWrapperV3(NormalizedRamObservationWrapperV2):
    """Normalized RAM V3 (split solid walls, hazards/gaps, and jump-pad rays)"""

    def __init__(
        self,
        env,
        n_lookahead: int = 3,
        dist_cap: float = 256.0,
        include_heading: bool = False,
        include_curvature: bool = True,
        log_distance: bool = True,
        include_rays: bool = True,
        n_rays: int = 11,
        ray_fov_deg: float = 120.0,
        ray_max_tiles: int = 32,
        ray_layout: str = "forward_clustered",
        include_velocity: bool = False,
        **extractor_kwargs,
    ):
        super().__init__(
            env,
            n_lookahead=n_lookahead,
            dist_cap=dist_cap,
            include_heading=include_heading,
            include_curvature=include_curvature,
            log_distance=log_distance,
            include_rays=include_rays,
            n_rays=n_rays,
            ray_fov_deg=ray_fov_deg,
            ray_max_tiles=ray_max_tiles,
            ray_layout=ray_layout,
            include_velocity=include_velocity,
            split_hazards=True,
            **extractor_kwargs,
        )

class TileMapMinimap:
    """Heading-aligned egocentric 2D semantic patch sampled from WRAM 128x128 tile map."""

    MAP_ADDR = 0x12800
    MAP_SIZE = 128
    PHYSICS_LUT_ADDR = 0xB00

    def __init__(self, grid_size: int = 24, tile_step: float = 1.25):
        self.grid_size = int(grid_size)
        self.tile_step = float(tile_step)
        self.space = spaces.Box(
            low=0, high=255, shape=(self.grid_size, self.grid_size, 4), dtype=np.uint8
        )

        # Place kart near bottom-center (row ~80% down) so ~24 tiles ahead are visible.
        ego_row = int(round(self.grid_size * 0.80))
        ego_col = (self.grid_size - 1) * 0.5
        rows = np.arange(self.grid_size, dtype=np.float32)
        cols = np.arange(self.grid_size, dtype=np.float32)
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        self._fwd_grid = (ego_row - rr) * self.tile_step
        self._right_grid = (cc - ego_col) * self.tile_step

        self._road_mask = np.array([i in ROAD_PHYSICS_BYTES for i in range(256)], dtype=bool)
        self._wall_mask = np.array([i in SOLID_WALL_PHYSICS_BYTES for i in range(256)], dtype=bool)
        self._hazard_mask = np.array([i in HAZARD_PHYSICS_BYTES for i in range(256)], dtype=bool)
        self._jump_mask = np.array([i in JUMP_PHYSICS_BYTES for i in range(256)], dtype=bool)

        self._cached_course: int | None = None
        self._is_road: np.ndarray | None = None
        self._is_wall: np.ndarray | None = None
        self._is_hazard: np.ndarray | None = None
        self._is_jump: np.ndarray | None = None

    def _update_cache(self, course: int, ram: np.ndarray) -> bool:
        if self._cached_course == course and self._is_road is not None:
            return True
        if ram.size < self.MAP_ADDR + self.MAP_SIZE * self.MAP_SIZE:
            return False
        tile_map = ram[self.MAP_ADDR : self.MAP_ADDR + self.MAP_SIZE * self.MAP_SIZE].reshape(
            self.MAP_SIZE, self.MAP_SIZE
        )
        phys_map = ram[self.PHYSICS_LUT_ADDR : self.PHYSICS_LUT_ADDR + 256][tile_map]
        self._is_road = self._road_mask[phys_map]
        self._is_wall = self._wall_mask[phys_map]
        self._is_hazard = self._hazard_mask[phys_map]
        self._is_jump = self._jump_mask[phys_map]
        self._cached_course = course
        return True

    def sample(
        self, course: int, ram: np.ndarray, kx: float, ky: float, heading_rad: float
    ) -> np.ndarray:
        if not self._update_cache(course, ram):
            return np.zeros((self.grid_size, self.grid_size, 4), dtype=np.uint8)

        tx0, ty0 = kx / 8.0, ky / 8.0
        fx, fy = math.cos(heading_rad), math.sin(heading_rad)
        rx, ry = -fy, fx

        xs = np.rint(tx0 + self._fwd_grid * fx + self._right_grid * rx).astype(np.int32)
        ys = np.rint(ty0 + self._fwd_grid * fy + self._right_grid * ry).astype(np.int32)
        oob = (xs < 0) | (xs >= self.MAP_SIZE) | (ys < 0) | (ys >= self.MAP_SIZE)
        xs_c = np.clip(xs, 0, self.MAP_SIZE - 1)
        ys_c = np.clip(ys, 0, self.MAP_SIZE - 1)

        out = np.zeros((self.grid_size, self.grid_size, 4), dtype=np.uint8)
        out[..., 0] = np.where((~oob) & self._is_road[ys_c, xs_c], 255, 0)
        out[..., 1] = np.where(oob | self._is_wall[ys_c, xs_c], 255, 0)
        out[..., 2] = np.where(oob | self._is_hazard[ys_c, xs_c], 255, 0)
        out[..., 3] = np.where((~oob) & self._is_jump[ys_c, xs_c], 255, 0)
        return out


from src.utils.bev_minimap import TileMapBEV


class RamBEVObservationWrapper(gym.ObservationWrapper):
    """High-res 6-channel BEV Minimap (with route + momentum) + compact kart physics RAM (no 1D rays)"""

    CHOICES = {
        "grid_size": [24, 32, 48],
        "tile_step": [0.6, 0.75, 0.8, 1.0],
        "kart_row_frac": [0.75, 0.85, 0.90],
        "route_waypoints": [0, 3, 4, 5],
        "ram_lookahead": [0, 1, 2],
        "momentum_ticks": [12.0, 16.0, 24.0, 32.0],
        "jitter_tiles": [0.0, 0.25, 0.4],
        "jitter_deg": [0.0, 2.0, 3.0],
    }

    def __init__(
        self,
        env,
        grid_size: int = 32,
        tile_step: float = 0.75,
        kart_row_frac: float = 0.90,
        route_waypoints: int = 4,
        ram_lookahead: int = 0,
        momentum_ticks: float = 12.0,
        jitter_tiles: float = 0.4,
        jitter_deg: float = 3.0,
    ):
        super().__init__(env)
        rom_path = cfg.BASE_DIR.parent / "data/SuperMarioKart-Snes/rom.sfc"
        self.apply_jitter = False

        self.bev = TileMapBEV(
            rom_path=rom_path,
            grid_size=grid_size,
            tile_step=tile_step,
            kart_row_frac=kart_row_frac,
            route_waypoints=route_waypoints,
            momentum_ticks=momentum_ticks,
            jitter_tiles=jitter_tiles,
            jitter_deg=jitter_deg,
        )
        self.extractor = make_ram_extractor_v2(
            rom_path,
            n_lookahead=ram_lookahead,
            include_heading=False,
            include_curvature=False,
            include_rays=False,
            include_velocity=True,
            include_gap_sensor=True,
        )
        self.extractor.raycaster = TileMapRaycaster(
            n_rays=11, fov_deg=180.0, max_tiles=32, ray_layout="forward_clustered"
        )
        self.observation_space = spaces.Dict({
            "map": self.bev.space,
            "ram": self.extractor.space,
        })

    def reset(self, **kwargs):
        self.bev.reset()
        self.extractor.reset()
        return super().reset(**kwargs)

    def observation(self, obs):
        base = self.env.unwrapped
        info = base.data.lookup_all()
        ram = base.get_ram()

        kx, ky = info["kart1_X"] / 4.0, info["kart1_Y"] / 4.0
        h_rad = self.extractor.waypoints.heading_to_angle(info["kart1_direction"])
        airborne_now = info.get("kart_status", 0) == 2

        # Update hidden raycaster for reward wrapper & gap sensor
        self.extractor.raycaster.cast(info["course"], ram, kx, ky, h_rad, airborne_now=airborne_now)

        ram_vec = self.extractor(info, ram=None)
        grid = self.bev.sample(info, ram, apply_jitter=self.apply_jitter)
        return {"map": grid, "ram": ram_vec}

class RamUltimateBEVObservationWrapper(gym.ObservationWrapper):
    """Dual-scale BEV (32x32 Near + 32x32 Far) + tangent compass + 4 sub-tile edge rays + gap sensor"""

    CHOICES = {
        "grid_size": [24, 32],
        "near_tile_step": [0.6, 0.75],
        "far_tile_step": [1.4, 1.6, 1.8],
        "momentum_ticks": [12.0, 16.0],
        "jitter_tiles": [0.0, 0.20, 0.25],
        "jitter_deg": [0.0, 1.5, 2.0],
    }

    def __init__(
        self,
        env,
        grid_size: int = 32,
        near_tile_step: float = 0.6,
        far_tile_step: float = 1.6,
        momentum_ticks: float = 12.0,
        jitter_tiles: float = 0.25,
        jitter_deg: float = 2.0,
    ):
        super().__init__(env)
        rom_path = cfg.BASE_DIR.parent / "data/SuperMarioKart-Snes/rom.sfc"
        self.apply_jitter = False

        self.bev = DualScaleTileMapBEV(
            rom_path=rom_path,
            grid_size=grid_size,
            near_tile_step=near_tile_step,
            far_tile_step=far_tile_step,
            momentum_ticks=momentum_ticks,
            jitter_tiles=jitter_tiles,
            jitter_deg=jitter_deg,
        )
        # Base 15-dim kart physics + gap sensor (no raw ROM waypoint lookahead)
        self.extractor = make_ram_extractor_v2(
            rom_path,
            n_lookahead=0,
            include_heading=False,
            include_curvature=False,
            include_rays=False,
            include_velocity=True,
            include_gap_sensor=True,
        )
        # Hidden raycaster for ProgressShapingRewardWrapper (gap/offroad-cut/hazard-prox)
        self.extractor.raycaster = TileMapRaycaster(
            n_rays=11, fov_deg=180.0, max_tiles=32, ray_layout="forward_clustered"
        )

        base_dim = self.extractor.size  # 15
        ram_dim = base_dim + 8          # +4 tangent compass + 4 edge clearances = 23
        # Explicit mirror plan for RandomMirrorWrapper:
        # negate v_lat(9), yaw_rate(10), sin_t0(15), sin_t1(17); reverse [L90, FL30, FR30, R90] (19..23)
        self._ram_mirror_plan = (
            np.array([9, 10, base_dim, base_dim + 2], dtype=np.int64),
            [(base_dim + 4, base_dim + 8)],
        )

        self.observation_space = spaces.Dict({
            "map_near": self.bev.near_space,
            "map_far": self.bev.far_space,
            "ram": spaces.Box(low=-1.0, high=1.0, shape=(ram_dim,), dtype=np.float32),
        })

    def reset(self, **kwargs):
        self.bev.reset()
        self.extractor.reset()
        return super().reset(**kwargs)

    def observation(self, obs):
        base = self.env.unwrapped
        info = base.data.lookup_all()
        ram = base.get_ram()

        kx, ky = info["kart1_X"] / 4.0, info["kart1_Y"] / 4.0
        h_rad = self.extractor.waypoints.heading_to_angle(info["kart1_direction"])
        airborne_now = info.get("kart_status", 0) == 2

        self.extractor.raycaster.cast(info["course"], ram, kx, ky, h_rad, airborne_now=airborne_now)

        base_ram = self.extractor(info, ram=None)
        near_grid, far_grid, extra_ram = self.bev.sample_dual(info, ram, apply_jitter=self.apply_jitter)
        return {
            "map_near": near_grid,
            "map_far": far_grid,
            "ram": np.concatenate([base_ram, extra_ram]),
        }
