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

        # Channel 4: Waypoint route polyline (intensity ramps 120 -> 255 forward)
        if self.route_waypoints > 0 and self.waypoints.has_course(course):
            seg_idx, _, _ = self.waypoints.project(course, kx, ky, heading_rad)
            pts = []
            for ahead in range(self.route_waypoints + 1):
                wx_p, wy_p = self.waypoints.target(course, seg_idx, ahead=ahead)
                c, r = self.world_to_grid(wx_p, wy_p, sample_kx, sample_ky, sample_h)
                pts.append((int(round(c)), int(round(r))))
            route_ch = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)
            n_segs = max(1, len(pts) - 1)
            for i in range(n_segs):
                intensity = int(120 + (135 * (i + 1)) / n_segs)
                cv2.line(route_ch, pts[i], pts[i + 1], intensity, thickness=3, lineType=cv2.LINE_AA)

            route_ch = cv2.GaussianBlur(route_ch, (5, 5), 0)
            route_ch[grid[:, :, 2] > 127] = 0
            grid[:, :, 4] = route_ch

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

class DualScaleTileMapBEV(TileMapBEV):
    """Dual-scale egocentric BEV (sharp near + wide far) with binary forward mask, tangent compass & edge rays."""

    def __init__(
        self,
        rom_path,
        grid_size: int = 32,
        near_tile_step: float = 0.6,
        far_tile_step: float = 1.6,
        near_kart_row_frac: float = 0.90,
        far_kart_row_frac: float = 0.85,
        momentum_ticks: float = 12.0,
        jitter_tiles: float = 0.25,
        jitter_deg: float = 2.0,
        compass_lookahead_tiles: float = 14.0,
        edge_ray_max_tiles: float = 6.0,
    ):
        super().__init__(
            rom_path=rom_path,
            grid_size=grid_size,
            tile_step=near_tile_step,
            kart_row_frac=near_kart_row_frac,
            route_waypoints=1,  # enables smoothed spine + progress field cache
            momentum_ticks=momentum_ticks,
            jitter_tiles=jitter_tiles,
            jitter_deg=jitter_deg,
        )
        self.far_tile_step = float(far_tile_step)
        self.far_kart_row = (self.grid_size - 1) * float(far_kart_row_frac)
        self.compass_lookahead_tiles = float(compass_lookahead_tiles)
        self.edge_ray_max_tiles = float(edge_ray_max_tiles)

        self.near_space = gym.spaces.Box(low=0, high=255, shape=(self.grid_size, self.grid_size, 6), dtype=np.uint8)
        self.far_space = gym.spaces.Box(low=0, high=255, shape=(self.grid_size, self.grid_size, 5), dtype=np.uint8)

        rows, cols = np.meshgrid(
            np.arange(self.grid_size, dtype=np.float32),
            np.arange(self.grid_size, dtype=np.float32),
            indexing="ij",
        )
        self._far_fwd_grid = (self.far_kart_row - rows) * self.far_tile_step
        self._far_right_grid = (cols - self.kart_col) * self.far_tile_step

        # Symmetric [L90, FL30, FR30, R90] so reversing the slice mirrors cleanly
        self._edge_angles = np.array(
            [-math.pi / 2.0, -math.pi / 6.0, math.pi / 6.0, math.pi / 2.0], dtype=np.float32
        )
        self._edge_steps = np.arange(0.25, self.edge_ray_max_tiles + 1e-6, 0.25, dtype=np.float32)
        self.last_far_grid: np.ndarray | None = None
        self._prog_map: np.ndarray | None = None
        self._spine_dist_map: np.ndarray | None = None
        self._spine_geom: dict | None = None

    def _update_cache(self, course: int, ram: np.ndarray) -> bool:
        prev_course = self._cached_course
        if not super()._update_cache(course, ram):
            return False
        if prev_course != course or self._spine_geom is None:
            if self.waypoints.has_course(course):
                self._prog_map, self._spine_dist_map, self._spine_geom = self._build_road_progress_field(
                    self.waypoints._points[course], self._terrain_maps[0]
                )
            else:
                self._prog_map = self._spine_dist_map = self._spine_geom = None
        return True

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
            pts = np.column_stack([(xs + 0.5) * 8.0, (ys + 0.5) * 8.0]).astype(np.float32)
            diff = pts[:, None, :] - spine[None, :, :]
            t = np.clip(np.sum(diff * seg[None, :, :], axis=2) / seg_len2[None, :], 0.0, 1.0)
            closest = spine[None, :, :] + t[:, :, None] * seg[None, :, :]
            dist = np.linalg.norm(pts[:, None, :] - closest, axis=2)
            idx = np.argmin(dist, axis=1)
            rows = np.arange(ys.size)
            prog_map[ys, xs] = (cum_len[idx] + t[rows, idx] * seg_len[idx]) / total_len
            dist_map[ys, xs] = dist[rows, idx] / 8.0

        return prog_map, dist_map, geom

    def reset(self) -> None:
        super().reset()
        self.last_far_grid = None

    def _project_spine(self, kx: float, ky: float, heading_rad: float) -> tuple[int, float, float]:
        g = self._spine_geom
        k = np.array([kx, ky], dtype=np.float32)
        t = np.clip(np.sum((k - g["a"]) * g["seg"], axis=1) / g["seg_len2"], 0.0, 1.0)
        dist = np.linalg.norm(k - (g["a"] + t[:, None] * g["seg"]), axis=1)
        h_vec = np.array([math.cos(heading_rad), math.sin(heading_rad)], dtype=np.float32)
        idx = int(np.argmin(dist + 12.0 * (1.0 - g["seg_dir"] @ h_vec)))
        kart_prog = float((g["cum_len"][idx] + t[idx] * g["seg_len"][idx]) / g["total_len"])
        return idx, float(t[idx]), kart_prog

    def _sample_patch(
        self, fwd_grid: np.ndarray, right_grid: np.ndarray,
        sample_kx: float, sample_ky: float, sample_h: float, kart_prog: float,
    ) -> np.ndarray:
        ch, sh = math.cos(sample_h), math.sin(sample_h)
        tx0, ty0 = sample_kx / 8.0, sample_ky / 8.0
        wx = np.rint(tx0 + fwd_grid * ch - right_grid * sh).astype(np.int32)
        wy = np.rint(ty0 + fwd_grid * sh + right_grid * ch).astype(np.int32)
        oob = (wx < 0) | (wx >= self.MAP_SIZE) | (wy < 0) | (wy >= self.MAP_SIZE)
        wx_c = np.clip(wx, 0, self.MAP_SIZE - 1)
        wy_c = np.clip(wy, 0, self.MAP_SIZE - 1)

        road_m, wall_m, haz_m, jump_m = self._terrain_maps
        out = np.zeros((self.grid_size, self.grid_size, 5), dtype=np.uint8)
        out[:, :, 0] = np.where(oob, 0, road_m[wy_c, wx_c])
        out[:, :, 1] = np.where(oob, 255, wall_m[wy_c, wx_c])
        out[:, :, 2] = np.where(oob, 0, haz_m[wy_c, wx_c])
        out[:, :, 3] = np.where(oob, 0, jump_m[wy_c, wx_c])

        # Channel 4: crisp binary "Road Ahead" mask (handles parallel lanes & forks with zero noise blur)
        if self._prog_map is not None:
            delta = (self._prog_map[wy_c, wx_c] - kart_prog + 0.5) % 1.0 - 0.5
            dist_grid = self._spine_dist_map[wy_c, wx_c]
            fwd_road = (
                (~oob)
                & (out[:, :, 0] > 127)
                & (out[:, :, 1] < 127)
                & (out[:, :, 2] < 127)
                & (delta > 0.002)
                & (delta < 0.35)
                & (dist_grid <= 12.0)
            )
            out[:, :, 4] = np.where(fwd_road, 255, 0).astype(np.uint8)
        return out

    def sample_dual(self, info: dict, ram: np.ndarray, apply_jitter: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (near_grid[H,W,6], far_grid[H,W,5], extra_ram[8]: compass(4) + edge_clear(4))."""
        course = int(info.get("course", 0))
        if not self._update_cache(course, ram):
            z_near = np.zeros((self.grid_size, self.grid_size, 6), dtype=np.uint8)
            z_far = np.zeros((self.grid_size, self.grid_size, 5), dtype=np.uint8)
            return z_near, z_far, np.zeros(8, dtype=np.float32)

        kx = float(info.get("kart1_X", 0.0)) / 4.0
        ky = float(info.get("kart1_Y", 0.0)) / 4.0
        heading_rad = self.waypoints.heading_to_angle(float(info.get("kart1_direction", 0.0)))

        if self._prev_pos is None:
            vx, vy = 0.0, 0.0
        else:
            dx, dy = kx - self._prev_pos[0], ky - self._prev_pos[1]
            vx, vy = (0.0, 0.0) if math.hypot(dx, dy) > 64.0 else (dx, dy)
        self._prev_pos = (kx, ky)
        self.last_vel = (vx, vy)

        # 1. Smoothed track-tangent compass (current + 14 tiles ahead)
        compass = np.zeros(4, dtype=np.float32)
        kart_prog = 0.0
        if self._spine_geom is not None:
            g = self._spine_geom
            idx, _, kart_prog = self._project_spine(kx, ky, heading_rad)
            # Current tangent
            t0 = g["seg_dir"][idx]
            rel0 = (math.atan2(float(t0[1]), float(t0[0])) - heading_rad + math.pi) % (2.0 * math.pi) - math.pi
            # Lookahead tangent (~14 tiles forward along smoothed spine)
            target_s = (kart_prog * g["total_len"] + self.compass_lookahead_tiles * 8.0) % g["total_len"]
            idx1 = int(np.clip(np.searchsorted(g["cum_len"], target_s, side="right") - 1, 0, len(g["seg_dir"]) - 1))
            t1 = g["seg_dir"][idx1]
            rel1 = (math.atan2(float(t1[1]), float(t1[0])) - heading_rad + math.pi) % (2.0 * math.pi) - math.pi
            compass[:] = (math.sin(rel0), math.cos(rel0), math.sin(rel1), math.cos(rel1))

        # 2. 4 un-jittered sub-tile edge-clearance rays: [L90, FL30, FR30, R90]
        _, wall_m, haz_m, _ = self._terrain_maps
        angles = heading_rad + self._edge_angles
        rx = np.rint(kx / 8.0 + np.outer(np.cos(angles), self._edge_steps)).astype(np.int32)
        ry = np.rint(ky / 8.0 + np.outer(np.sin(angles), self._edge_steps)).astype(np.int32)
        r_oob = (rx < 0) | (rx >= self.MAP_SIZE) | (ry < 0) | (ry >= self.MAP_SIZE)
        rx_c = np.clip(rx, 0, self.MAP_SIZE - 1)
        ry_c = np.clip(ry, 0, self.MAP_SIZE - 1)
        blocked = r_oob | (wall_m[ry_c, rx_c] > 0) | (haz_m[ry_c, rx_c] > 0)
        n_steps = self._edge_steps.size
        hit_idx = np.where(blocked.any(axis=1), blocked.argmax(axis=1), n_steps)
        edge_clear = (hit_idx * 0.25 / self.edge_ray_max_tiles).astype(np.float32)

        # 3. Shared micro-jitter across both scales so near & far stay aligned
        sample_kx, sample_ky, sample_h = kx, ky, heading_rad
        if apply_jitter and (self.jitter_tiles > 0.0 or self.jitter_rad > 0.0):
            sample_kx += float(self._rng.uniform(-self.jitter_tiles, self.jitter_tiles)) * 8.0
            sample_ky += float(self._rng.uniform(-self.jitter_tiles, self.jitter_tiles)) * 8.0
            sample_h += float(self._rng.uniform(-self.jitter_rad, self.jitter_rad))

        near5 = self._sample_patch(self._fwd_grid, self._right_grid, sample_kx, sample_ky, sample_h, kart_prog)
        far5 = self._sample_patch(self._far_fwd_grid, self._far_right_grid, sample_kx, sample_ky, sample_h, kart_prog)

        # Append momentum line as channel 5 on Near grid
        near6 = np.zeros((self.grid_size, self.grid_size, 6), dtype=np.uint8)
        near6[:, :, :5] = near5
        mom_ch = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)
        if math.hypot(vx, vy) > 0.05:
            ec, er = self.world_to_grid(
                kx + vx * self.momentum_ticks, ky + vy * self.momentum_ticks, sample_kx, sample_ky, sample_h
            )
            cv2.line(
                mom_ch,
                (int(round(self.kart_col)), int(round(self.kart_row))),
                (int(round(ec)), int(round(er))),
                255, thickness=1, lineType=cv2.LINE_AA,
            )
        near6[:, :, 5] = mom_ch

        self.last_grid = near6
        self.last_far_grid = far5
        return near6, far5, np.concatenate([compass, edge_clear]).astype(np.float32)

    def render_rgb(self, grid: np.ndarray, out_size: int = 256, info: dict | None = None, overlays=None) -> np.ndarray:
        """Render Near BEV with a live Far-field Picture-in-Picture inset in the top-left corner."""
        canvas = super().render_rgb(grid, out_size=out_size, info=info, overlays=overlays)
        if self.last_far_grid is not None:
            pip = max(64, out_size // 3)
            far_rgb = super().render_rgb(self.last_far_grid, out_size=pip, info=None, overlays=None)
            cv2.rectangle(far_rgb, (0, 0), (pip - 1, pip - 1), (255, 255, 255), 1)
            cv2.putText(far_rgb, "FAR", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            canvas[4 : 4 + pip, 4 : 4 + pip] = far_rgb
        return canvas
