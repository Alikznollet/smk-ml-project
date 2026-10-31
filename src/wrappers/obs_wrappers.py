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

class RamFeatureExtractor:
    """RAM variables + ROM waypoints -> one float32 feature vector in [-1, 1].

    Plain class (not a wrapper), so any wrapper can share it and the ROM is parsed once.

    Layout:  scalars | surface one-hot (+ "other") | sin, cos of heading |
             (sin, cos, distance) per lookahead waypoint | waypoint-valid flag
    """

    # variable -> value that maps to 1.0. Zero-centred, so a signed speed keeps its sign.
    SCALARS = {"kart1_speed": 1200.0, "item_box": 15.0, "coins": 10.0, "isTurnedAround": 1.0}
    # surface ids: road, sand, wall. Anything else lands in the extra "other" slot.
    SURFACES = (64, 84, 128)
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

        course, cp = info["course"], info["current_checkpoint"]
        kx, ky = info["kart1_X"] / 4.0, info["kart1_Y"] / 4.0 # We divide by 4 because the position is stored as "sub-pixels"
        valid = self.waypoints.has_course(course)
        if valid and course not in self._courses_checked:
            self._check_course(course, info)

        for i in range(self.n_lookahead):
            if valid:
                tx, ty = self.waypoints.target(course, cp, ahead=i)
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
        _, ram = _probe(env)
        self.observation_space = spaces.Box(0, 255, shape=ram.shape, dtype=np.uint8)

    def observation(self, obs):
        return np.asarray(self.env.unwrapped.get_ram(), dtype=np.uint8)


class RetroImageRamObservationWrapper(gym.ObservationWrapper):
    """RAM + Image"""

    def __init__(self, env):
        super().__init__(env)
        _, ram = _probe(env)
        self.observation_space = spaces.Dict(
            {
                # Explicitly define the downscaled shape
                "image": spaces.Box(0, 255, shape=(84, 84, 1), dtype=np.uint8),
                "ram": spaces.Box(0, 255, shape=ram.shape, dtype=np.uint8),
            }
        )

    def observation(self, obs):
        retro_env = self.env.unwrapped
        
        # 1. Grab raw screen and apply the conversion
        raw_screen = retro_env.get_screen()
        gray = cv2.cvtColor(raw_screen, cv2.COLOR_RGB2GRAY)
        small_image = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        
        return {
            "image": small_image[:, :, None], # Add channel dimension for CnnPolicy
            "ram": np.asarray(retro_env.get_ram(), dtype=np.uint8),
        }


# Optional: read only specific named variables (defined in the game's data.json)
# instead of the full RAM dump. Much smaller and far easier to learn from.
class RetroVariablesObservationWrapper(gym.ObservationWrapper):
    """Variables (Improved RAM)"""

    def __init__(self, env, names):
        super().__init__(env)
        self.names = list(names)
        env.reset()
        known = env.unwrapped.data.lookup_all()
        missing = [n for n in self.names if n not in known]
        if missing:
            raise KeyError(f"Variables not in data.json: {missing}. Available: {list(known)}")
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
