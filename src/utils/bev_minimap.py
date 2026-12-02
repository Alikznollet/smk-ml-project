"""Egocentric Bird's-Eye View (BEV) WRAM minimap + RGB debug visualizer."""

from __future__ import annotations

import math
from typing import Callable

import cv2
import gymnasium as gym
import numpy as np

from src.utils.rom_tables import load_ai_targets
from src.utils.track_geometry import TrackWaypoints

ROAD_PHYSICS_BYTES = frozenset({
    0x10, 0x12, 0x14, 0x16, 0x1A, 0x1C, 0x1E,
    0x40, 0x42, 0x44, 0x46, 0x48, 0x4A, 0x4C, 0x4E, 0x50,
})
SOLID_WALL_PHYSICS_BYTES = frozenset({0x80, 0x82, 0x84})
HAZARD_PHYSICS_BYTES = frozenset({0x20, 0x22, 0x24, 0x26, 0x28})
JUMP_PHYSICS_BYTES = frozenset({0x10})


class TileMapBEV:
    """Samples a 6-channel egocentric minimap directly from SNES WRAM + ROM waypoints."""

    MAP_ADDR = 0x12800
    MAP_SIZE = 128
    PHYSICS_LUT_ADDR = 0xB00

    def __init__(
        self,
        rom_path,
        grid_size: int = 32,
        tile_step: float = 0.6,
        kart_row_frac: float = 0.90,
        route_waypoints: int = 4,
        momentum_ticks: float = 24.0,
        jitter_tiles: float = 0.0,
        jitter_deg: float = 0.0,
    ):
        self.grid_size = int(grid_size)
        self.tile_step = float(tile_step)
        self.kart_col = (self.grid_size - 1) * 0.5
        self.kart_row = (self.grid_size - 1) * float(kart_row_frac)
        self.route_waypoints = int(route_waypoints)
        self.momentum_ticks = float(momentum_ticks)
        self.jitter_tiles = float(jitter_tiles)
        self.jitter_rad = math.radians(jitter_deg)
        self._rng = np.random.default_rng()

        self.waypoints = TrackWaypoints(load_ai_targets(rom_path))
        self.space = gym.spaces.Box(
            low=0, high=255, shape=(self.grid_size, self.grid_size, 6), dtype=np.uint8
        )

        # Precompute local egocentric offsets (fwd = up, right = right) for every pixel
        rows, cols = np.meshgrid(
            np.arange(self.grid_size, dtype=np.float32),
            np.arange(self.grid_size, dtype=np.float32),
            indexing="ij",
        )
        self._fwd_grid = (self.kart_row - rows) * self.tile_step
        self._right_grid = (cols - self.kart_col) * self.tile_step

        self._road_mask = np.array([i in ROAD_PHYSICS_BYTES for i in range(256)], dtype=np.uint8) * 255
        self._wall_mask = np.array([i in SOLID_WALL_PHYSICS_BYTES for i in range(256)], dtype=np.uint8) * 255
        self._hazard_mask = np.array([i in HAZARD_PHYSICS_BYTES for i in range(256)], dtype=np.uint8) * 255
        self._jump_mask = np.array([i in JUMP_PHYSICS_BYTES for i in range(256)], dtype=np.uint8) * 255

        self._cached_course: int | None = None
        self._terrain_maps: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._prev_pos: tuple[float, float] | None = None
        self.last_vel: tuple[float, float] = (0.0, 0.0)
        self.last_grid: np.ndarray | None = None
        self._prog_map: np.ndarray | None = None
        self._spine_dist_map: np.ndarray | None = None
        self._spine_geom: dict | None = None

    def reset(self) -> None:
        self._prev_pos = None
        self.last_vel = (0.0, 0.0)
        self.last_grid = None

    def _update_cache(self, course: int, ram: np.ndarray) -> bool:
        if self._cached_course == course and self._terrain_maps is not None:
            return True
        if ram is None or ram.size < self.MAP_ADDR + self.MAP_SIZE * self.MAP_SIZE:
            return False

        tile_map = ram[self.MAP_ADDR : self.MAP_ADDR + self.MAP_SIZE * self.MAP_SIZE].reshape(
            self.MAP_SIZE, self.MAP_SIZE
        )
        phys_lut = ram[self.PHYSICS_LUT_ADDR : self.PHYSICS_LUT_ADDR + 256]
        phys_map = phys_lut[tile_map]

        self._terrain_maps = (
            self._road_mask[phys_map],
            self._wall_mask[phys_map],
            self._hazard_mask[phys_map],
            self._jump_mask[phys_map],
        )
        if self.route_waypoints > 0 and self.waypoints.has_course(course):
            self._prog_map, self._spine_dist_map, self._spine_geom = self._build_road_progress_field(
                self.waypoints._points[course], self._terrain_maps[0]
            )
        else:
            self._prog_map = self._spine_dist_map = self._spine_geom = None
        self._cached_course = course
        return True

    def world_to_grid(
        self, px: float, py: float, kx: float, ky: float, heading_rad: float
    ) -> tuple[float, float]:
        """Convert world pixel coords (kart1_X/4, kart1_Y/4) -> (col, row) on the BEV grid."""
        dx_t = (px - kx) / 8.0
        dy_t = (py - ky) / 8.0
        ch, sh = math.cos(heading_rad), math.sin(heading_rad)
        fwd = dx_t * ch + dy_t * sh
        right = -dx_t * sh + dy_t * ch
        col = self.kart_col + right / self.tile_step
        row = self.kart_row - fwd / self.tile_step
        return col, row

    def sample(self, info: dict, ram: np.ndarray, apply_jitter: bool = False) -> np.ndarray:
        """Return (H, W, 6) uint8 egocentric BEV grid."""
        course = int(info.get("course", 0))
        if not self._update_cache(course, ram):
            return np.zeros((self.grid_size, self.grid_size, 6), dtype=np.uint8)

        kx = float(info.get("kart1_X", 0.0)) / 4.0
        ky = float(info.get("kart1_Y", 0.0)) / 4.0
        heading_rad = self.waypoints.heading_to_angle(float(info.get("kart1_direction", 0.0)))

        # Frame-to-frame world velocity (px/tick) with Lakitu/reset teleport guard
        if self._prev_pos is None:
            vx, vy = 0.0, 0.0
        else:
            dx, dy = kx - self._prev_pos[0], ky - self._prev_pos[1]
            vx, vy = (0.0, 0.0) if math.hypot(dx, dy) > 64.0 else (dx, dy)
        self._prev_pos = (kx, ky)
        self.last_vel = (vx, vy)

        # Optional micro-jitter during training to prevent pixel-exact memorization
        sample_kx, sample_ky, sample_h = kx, ky, heading_rad
        if apply_jitter and (self.jitter_tiles > 0.0 or self.jitter_rad > 0.0):
            sample_kx += float(self._rng.uniform(-self.jitter_tiles, self.jitter_tiles)) * 8.0
            sample_ky += float(self._rng.uniform(-self.jitter_tiles, self.jitter_tiles)) * 8.0
            sample_h += float(self._rng.uniform(-self.jitter_rad, self.jitter_rad))

        ch, sh = math.cos(sample_h), math.sin(sample_h)
        tx0, ty0 = sample_kx / 8.0, sample_ky / 8.0

        wx = np.rint(tx0 + self._fwd_grid * ch - self._right_grid * sh).astype(np.int32)
        wy = np.rint(ty0 + self._fwd_grid * sh + self._right_grid * ch).astype(np.int32)
        oob = (wx < 0) | (wx >= self.MAP_SIZE) | (wy < 0) | (wy >= self.MAP_SIZE)
        wx_c = np.clip(wx, 0, self.MAP_SIZE - 1)
        wy_c = np.clip(wy, 0, self.MAP_SIZE - 1)

        road_m, wall_m, haz_m, jump_m = self._terrain_maps
        grid = np.zeros((self.grid_size, self.grid_size, 6), dtype=np.uint8)
        grid[:, :, 0] = np.where(oob, 0, road_m[wy_c, wx_c])
        grid[:, :, 1] = np.where(oob, 255, wall_m[wy_c, wx_c])
        grid[:, :, 2] = np.where(oob, 0, haz_m[wy_c, wx_c])
        grid[:, :, 3] = np.where(oob, 0, jump_m[wy_c, wx_c])

        # Channel 4: Road-only forward progress gradient (handles parallel lanes & forks cleanly)
        if self.route_waypoints > 0 and self._prog_map is not None and self._spine_geom is not None:
            g = self._spine_geom
            k = np.array([kx, ky], dtype=np.float32)
            t = np.clip(np.sum((k - g["a"]) * g["seg"], axis=1) / g["seg_len2"], 0.0, 1.0)
            dist = np.linalg.norm(k - (g["a"] + t[:, None] * g["seg"]), axis=1)
            h_vec = np.array([math.cos(heading_rad), math.sin(heading_rad)], dtype=np.float32)
            idx = int(np.argmin(dist + 12.0 * (1.0 - g["seg_dir"] @ h_vec)))
            kart_prog = float((g["cum_len"][idx] + t[idx] * g["seg_len"][idx]) / g["total_len"])

            prog_grid = self._prog_map[wy_c, wx_c]
            dist_grid = self._spine_dist_map[wy_c, wx_c]
            delta = (prog_grid - kart_prog + 0.5) % 1.0 - 0.5

            # Scale brightness over ~22 tiles of forward track length (consistent across all tracks)
            lookahead_laps = (22.0 * 8.0) / g["total_len"]
            fwd = np.clip(delta / lookahead_laps, 0.0, 1.0)
            # Keep parallel lanes bright (<=10 tiles from spine), fade unrelated distant road
            corridor = np.exp(-np.maximum(0.0, dist_grid - 10.0) / 8.0)
            valid = (~oob) & (grid[:, :, 0] > 127) & (grid[:, :, 1] < 127) & (grid[:, :, 2] < 127) & (delta > 0.0)
            grid[:, :, 4] = np.where(valid, np.rint(fwd * corridor * 255.0), 0).astype(np.uint8)

        # Channel 5: Projected momentum line (~0.4s ahead)
        mom_ch = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)
        if math.hypot(vx, vy) > 0.05:
            end_x = kx + vx * self.momentum_ticks
            end_y = ky + vy * self.momentum_ticks
            ec, er = self.world_to_grid(end_x, end_y, sample_kx, sample_ky, sample_h)
            start_pt = (int(round(self.kart_col)), int(round(self.kart_row)))
            end_pt = (int(round(ec)), int(round(er)))
            cv2.line(mom_ch, start_pt, end_pt, 255, thickness=1, lineType=cv2.LINE_AA)
        grid[:, :, 5] = mom_ch

        self.last_grid = grid
        return grid

    def render_rgb(
        self,
        grid: np.ndarray,
        out_size: int = 256,
        info: dict | None = None,
        overlays: list[Callable[[np.ndarray, dict], None]] | None = None,
    ) -> np.ndarray:
        """Render the 6-channel BEV grid as an upscaled RGB image with optional custom overlays."""
        h, w = grid.shape[:2]
        rgb = np.full((h, w, 3), (38, 42, 48), dtype=np.uint8)  # Off-road dark slate

        rgb[grid[:, :, 0] > 127] = (145, 148, 155)  # Road (light gray)
        rgb[grid[:, :, 1] > 127] = (235, 165, 45)   # Solid Wall (amber)
        rgb[grid[:, :, 2] > 127] = (225, 50, 55)    # Fatal Hazard: water/lava/pit (red)
        rgb[grid[:, :, 3] > 127] = (255, 240, 60)   # Jump pad (yellow)

        # Blend route polyline (cyan) and momentum channel (magenta)
        if grid.shape[2] >= 5:
            route = (grid[:, :, 4].astype(np.float32) / 255.0)[..., None]
            rgb = np.clip(rgb * (1.0 - 0.75 * route) + np.array([40, 235, 255]) * (0.75 * route), 0, 255).astype(np.uint8)
        if grid.shape[2] >= 6:
            mom = (grid[:, :, 5].astype(np.float32) / 255.0)[..., None]
            rgb = np.clip(rgb * (1.0 - 0.8 * mom) + np.array([255, 70, 230]) * (0.8 * mom), 0, 255).astype(np.uint8)

        # Nearest-neighbor upscale so you can inspect the exact pixels the CNN sees
        canvas = cv2.resize(rgb, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
        scale = out_size / float(w)
        kart_px = (int(round((self.kart_col + 0.5) * scale)), int(round((self.kart_row + 0.5) * scale)))

        ctx = {
            "bev": self,
            "info": info or {},
            "scale": scale,
            "out_size": out_size,
            "kart_px": kart_px,
            "vel": self.last_vel,
        }
        if overlays:
            for draw_fn in overlays:
                draw_fn(canvas, ctx)

        return canvas

    def _build_road_progress_field(
        self, raw_px: tuple[tuple[float, float], ...], road_m: np.ndarray, smooth_passes: int = 4
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Precompute per-tile lap progress [0, 1) and distance-to-spine (tiles) for all road pixels."""
        spine = np.asarray(raw_px, dtype=np.float32)
        for _ in range(smooth_passes):
            spine = 0.25 * np.roll(spine, 1, axis=0) + 0.5 * spine + 0.25 * np.roll(spine, -1, axis=0)

        b = np.roll(spine, -1, axis=0)
        seg = b - spine
        seg_len2 = np.maximum(np.sum(seg * seg, axis=1), 1e-6)
        seg_len = np.sqrt(seg_len2)
        cum_len = np.concatenate([[0.0], np.cumsum(seg_len[:-1])])
        total_len = max(float(np.sum(seg_len)), 1e-6)
        geom = {
            "a": spine, "seg": seg, "seg_len2": seg_len2, "seg_len": seg_len,
            "seg_dir": seg / seg_len[:, None], "cum_len": cum_len, "total_len": total_len,
        }

        prog_map = np.full(road_m.shape, -1.0, dtype=np.float32)
        dist_map = np.full(road_m.shape, 999.0, dtype=np.float32)

        ys, xs = np.nonzero(road_m > 0)
        if ys.size > 0:
            pts = np.column_stack([(xs + 0.5) * 8.0, (ys + 0.5) * 8.0]).astype(np.float32)  # (M, 2)
            diff = pts[:, None, :] - spine[None, :, :]                                      # (M, N, 2)
            t = np.clip(np.sum(diff * seg[None, :, :], axis=2) / seg_len2[None, :], 0.0, 1.0)
            closest = spine[None, :, :] + t[:, :, None] * seg[None, :, :]
            dist = np.linalg.norm(pts[:, None, :] - closest, axis=2)                        # (M, N)
            idx = np.argmin(dist, axis=1)
            rows = np.arange(ys.size)
            prog_map[ys, xs] = (cum_len[idx] + t[rows, idx] * seg_len[idx]) / total_len
            dist_map[ys, xs] = dist[rows, idx] / 8.0                                        # in tiles

        return prog_map, dist_map, geom
