import math
from typing import Callable

import cv2
import dearpygui.dearpygui as dpg
import numpy as np

import src.config.config as cfg
from src.rendering.dpg_widget import DPGWidget
from src.utils.bev_minimap import TileMapBEV


def draw_default_kart_and_vectors(canvas: np.ndarray, ctx: dict) -> None:
    """Default overlay: kart marker, forward heading arrow, velocity/drift vector, and waypoint dots."""
    bev: TileMapBEV = ctx["bev"]
    info: dict = ctx["info"]
    scale: float = ctx["scale"]
    kx_px, ky_px = ctx["kart_px"]

    # 1. Waypoint dots (0 = current, 1..3 = upcoming)
    course = info.get("course")
    if course is not None and bev.waypoints.has_course(int(course)):
        cp = int(info.get("current_checkpoint", 0))
        kx = float(info.get("kart1_X", 0.0)) / 4.0
        ky = float(info.get("kart1_Y", 0.0)) / 4.0
        h_rad = bev.waypoints.heading_to_angle(float(info.get("kart1_direction", 0.0)))
        seg_idx, _, _ = bev.waypoints.project(int(course), kx, ky, h_rad)
        for ahead in range(1, bev.route_waypoints + 1):
            wx, wy = bev.waypoints.target(int(course), seg_idx, ahead=ahead)
            c, r = bev.world_to_grid(wx, wy, kx, ky, h_rad)
            px, py = int(round((c + 0.5) * scale)), int(round((r + 0.5) * scale))
            if 0 <= px < ctx["out_size"] and 0 <= py < ctx["out_size"]:
                cv2.circle(canvas, (px, py), 4, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.putText(canvas, str(ahead), (px + 5, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    # 2. Forward heading arrow (always straight up in egocentric view)
    cv2.arrowedLine(canvas, (kx_px, ky_px), (kx_px, ky_px - 22), (80, 255, 110), 2, cv2.LINE_AA, tipLength=0.35)

    # 3. True velocity / drift vector (magenta arrow)
    vx, vy = ctx["vel"]
    speed_px = math.hypot(vx, vy)
    if speed_px > 0.05:
        h_rad = bev.waypoints.heading_to_angle(float(info.get("kart1_direction", 0.0)))
        ch, sh = math.cos(h_rad), math.sin(h_rad)
        v_fwd = vx * ch + vy * sh
        v_right = -vx * sh + vy * ch
        # Scale velocity arrow by momentum horizon
        dx_draw = int(round((v_right * bev.momentum_ticks / 8.0) / bev.tile_step * scale))
        dy_draw = int(round(-(v_fwd * bev.momentum_ticks / 8.0) / bev.tile_step * scale))
        cv2.arrowedLine(
            canvas, (kx_px, ky_px), (kx_px + dx_draw, ky_px + dy_draw),
            (255, 60, 230), 2, cv2.LINE_AA, tipLength=0.25,
        )

    # 4. Kart center dot
    cv2.circle(canvas, (kx_px, ky_px), 5, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (kx_px, ky_px), 5, (0, 0, 0), 1, cv2.LINE_AA)


class MinimapWidget(DPGWidget):
    """Live egocentric BEV minimap viewer for both PLAY and EVALUATE modes."""

    def __init__(self, display_size: int = 256, grid_size: int = 32, tile_step: float = 0.6):
        self.display_size = int(display_size)
        self.texture_tag = f"tex_minimap_{id(self)}"
        self.image_tag = f"img_minimap_{id(self)}"
        self.bev = TileMapBEV(
            rom_path=cfg.BASE_DIR.parent / "data/SuperMarioKart-Snes/rom.sfc",
            grid_size=grid_size,
            tile_step=tile_step,
        )
        self.overlays: list[Callable[[np.ndarray, dict], None]] = [draw_default_kart_and_vectors]

    def add_overlay(self, draw_fn: Callable[[np.ndarray, dict], None]) -> None:
        """Register any custom draw_fn(canvas_rgb, ctx) to draw extra telemetry onto the map."""
        self.overlays.append(draw_fn)

    def build(self, parent_tag: str):
        blank = np.zeros(self.display_size * self.display_size * 4, dtype=np.float32)
        with dpg.texture_registry(show=False):
            dpg.add_dynamic_texture(
                width=self.display_size,
                height=self.display_size,
                default_value=blank,
                tag=self.texture_tag,
            )
        with dpg.group(parent=parent_tag):
            dpg.add_text("BEV MINIMAP (LIVE)", color=(80, 235, 255))
            dpg.add_separator()
            dpg.add_image(self.texture_tag, width=self.display_size, height=self.display_size, tag=self.image_tag)
            dpg.add_text("Red=Hazard  Amber=Wall  Cyan=Route  Pink=Vel", color=(160, 160, 160))
            dpg.add_spacer(height=8)

    def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
        # Prefer the exact BEV grid from the AI's obs wrapper if present; else sample live from WRAM
        grid = info.get("bev_grid")
        if grid is None:
            ram = info.get("ram")
            if ram is None:
                return
            grid = self.bev.sample(info, ram, apply_jitter=False)
        else:
            # Keep velocity in sync for the overlay arrow
            if "bev_vel" in info:
                self.bev.last_vel = info["bev_vel"]

        rgb = self.bev.render_rgb(grid, out_size=self.display_size, info=info, overlays=self.overlays)
        rgba = np.concatenate(
            [rgb.astype(np.float32) / 255.0, np.ones((self.display_size, self.display_size, 1), dtype=np.float32)],
            axis=2,
        ).flatten()
        dpg.set_value(self.texture_tag, rgba)
