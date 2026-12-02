"""Training-only spatial data augmentation wrappers."""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class RandomMirrorWrapper(gym.Wrapper):
    """Randomly mirror observations and LEFT/RIGHT actions on each episode reset.

    Place outermost (after SkipFrame, before Monitor) on training envs only.
    Works with both Dict (RamMinimapObservationWrapper) and 1D (V2/V3) obs spaces.
    """

    LEFT_BTN_IDX = 6
    RIGHT_BTN_IDX = 7

    def __init__(self, env, p: float = 0.5):
        super().__init__(env)
        self.p = float(p)
        self._rng = np.random.default_rng()
        self._mirrored = False

        self._action_swap = self._build_action_swap(env)
        self._negate_idx, self._reverse_slices = self._build_ram_mirror_plan(env)

    @classmethod
    def _build_action_swap(cls, env) -> np.ndarray | None:
        curr = env
        actions = None
        while curr is not None:
            if "_actions" in curr.__dict__:
                actions = curr.__dict__["_actions"]
                break
            curr = curr.__dict__.get("env")
        if actions is None:
            return None

        swap = np.arange(len(actions), dtype=np.int64)
        for idx, arr in enumerate(actions):
            flipped = arr.copy()
            flipped[cls.LEFT_BTN_IDX], flipped[cls.RIGHT_BTN_IDX] = (
                arr[cls.RIGHT_BTN_IDX],
                arr[cls.LEFT_BTN_IDX],
            )
            match = next(
                (j for j, cand in enumerate(actions) if np.array_equal(cand, flipped)),
                idx,
            )
            swap[idx] = match
        return swap

    @staticmethod
    def _build_ram_mirror_plan(env) -> tuple[np.ndarray, list[tuple[int, int]]]:
        curr = env
        extractor = None
        while curr is not None:
            if "_ram_mirror_plan" in curr.__dict__:
                return curr.__dict__["_ram_mirror_plan"]
            ext = curr.__dict__.get("extractor")
            if ext is not None and extractor is None:
                extractor = ext
            curr = curr.__dict__.get("env")

        if extractor is None or not hasattr(extractor, "include_curvature"):
            return np.array([], dtype=np.int64), []

        negate: list[int] = []
        reverse_slices: list[tuple[int, int]] = []

        # Layout in RamFeatureExtractorV2:
        # [SCALARS(4), surface(4), vel(3?), heading(2?), waypoints(3 or 6 * N), valid(1), rays(C*R?), gap(3?)]
        i = len(extractor.SCALARS) + 4

        if getattr(extractor, "include_velocity", False):
            # [v_fwd, v_lat, yaw_rate/slip] -> negate v_lat and yaw_rate/slip
            negate.extend([i + 1, i + 2])
            i += 3

        if getattr(extractor, "include_heading", False):
            raise ValueError("RandomMirrorWrapper requires include_heading=False.")

        for _ in range(extractor.n_lookahead):
            # [sin(rel), cos(rel), dist] -> negate sin(rel)
            negate.append(i)
            i += 3
            if extractor.include_curvature:
                # [sin(turn), cos(turn), seg_len] -> negate sin(turn)
                negate.append(i)
                i += 3

        i += 1  # waypoint-valid flag

        if getattr(extractor, "include_rays", False) and extractor.raycaster is not None:
            n_rays = extractor.raycaster.n_rays
            n_ch = extractor.raycaster.n_channels
            for _ in range(n_ch):
                reverse_slices.append((i, i + n_rays))
                i += n_rays

        return np.asarray(negate, dtype=np.int64), reverse_slices

    def _mirror_ram(self, ram: np.ndarray) -> np.ndarray:
        out = ram.copy()
        if self._negate_idx.size > 0:
            out[self._negate_idx] = -out[self._negate_idx]
        for start, end in self._reverse_slices:
            out[start:end] = out[start:end][::-1]
        return out

    def _mirror_obs(self, obs):
        if not self._mirrored:
            return obs
        if isinstance(obs, dict):
            mirrored = dict(obs)
            for k, v in mirrored.items():
                if isinstance(v, np.ndarray) and v.ndim == 3:
                    mirrored[k] = v[:, ::-1, :].copy()
            if "ram" in mirrored:
                mirrored["ram"] = self._mirror_ram(mirrored["ram"])
            return mirrored
        if isinstance(obs, np.ndarray) and obs.ndim == 1:
            return self._mirror_ram(obs)
        return obs

    def reset(self, **kwargs):
        seed = kwargs.get("seed")
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._mirrored = bool(self._rng.random() < self.p)
        obs, info = self.env.reset(**kwargs)
        return self._mirror_obs(obs), info

    def step(self, action):
        if self._mirrored and self._action_swap is not None:
            action = int(self._action_swap[int(action)])
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._mirror_obs(obs), reward, terminated, truncated, info
