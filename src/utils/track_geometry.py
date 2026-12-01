import math
from typing import Iterable, Mapping, Sequence
import numpy as np


class TrackWaypoints:
    """Per-course waypoint list plus nearest-segment projection and geometry."""

    def __init__(self, targets: Mapping[int, Sequence], scale: float = 8.0, index_offset: int = 0,
                 angle_sign: float = 1.0, angle_offset: float = -math.pi / 2):
        self.scale = scale
        self.index_offset = index_offset
        self.angle_sign = angle_sign
        self.angle_offset = angle_offset
        self._points = {
            course: tuple((r.x * scale, r.y * scale) for r in records)
            for course, records in targets.items()
        }

        # Precompute closed-loop segment geometry for fast nearest-segment lookup
        self._geom: dict[int, dict[str, np.ndarray | float]] = {}
        for course, pts in self._points.items():
            if len(pts) < 2:
                continue
            a = np.asarray(pts, dtype=np.float32)               # (N, 2)
            b = np.roll(a, -1, axis=0)                          # (N, 2)
            seg = b - a                                         # (N, 2)
            seg_len2 = np.maximum(np.sum(seg * seg, axis=1), 1e-6)
            seg_len = np.sqrt(seg_len2)
            seg_dir = seg / seg_len[:, None]                    # unit tangents
            cum_len = np.concatenate([[0.0], np.cumsum(seg_len[:-1])])
            total_len = float(np.sum(seg_len))
            self._geom[course] = {
                "a": a,
                "seg": seg,
                "seg_len2": seg_len2,
                "seg_len": seg_len,
                "seg_dir": seg_dir,
                "cum_len": cum_len,
                "total_len": max(total_len, 1e-6),
            }

    def has_course(self, course: int) -> bool:
        return len(self._points.get(course, ())) > 0

    def count(self, course: int) -> int:
        return len(self._points.get(course, ()))

    def target(self, course: int, index: int, ahead: int = 0) -> tuple[float, float]:
        """Waypoint `ahead` steps past `index`, wrapping around the lap."""
        points = self._points[course]
        return points[(index + self.index_offset + ahead) % len(points)]

    def heading_to_angle(self, heading: float) -> float:
        return self.angle_sign * heading / 256.0 * 2.0 * math.pi + self.angle_offset

    def relative_angle(self, kart_x: float, kart_y: float, heading: float, tx: float, ty: float) -> float:
        to_target = math.atan2(ty - kart_y, tx - kart_x)
        diff = to_target - self.heading_to_angle(heading)
        return (diff + math.pi) % (2.0 * math.pi) - math.pi

    def project(
        self, course: int, kx: float, ky: float, heading_rad: float | None = None
    ) -> tuple[int, float, float]:
        """Project (kx, ky) onto the nearest track segment.

        Returns (seg_idx, seg_t, arc_progress_in_0_1).
        Waypoint `seg_idx` is behind the kart; `seg_idx + 1` is the next waypoint ahead.
        """
        g = self._geom[course]
        a = g["a"]
        seg = g["seg"]
        k = np.array([kx, ky], dtype=np.float32)

        t = np.clip(np.sum((k - a) * seg, axis=1) / g["seg_len2"], 0.0, 1.0)
        closest = a + t[:, None] * seg
        dist = np.linalg.norm(k - closest, axis=1)

        if heading_rad is not None:
            # Mild tie-breaker (max 24px = 3 tiles) so MC2's overpass picks the aligned road
            h_vec = np.array([math.cos(heading_rad), math.sin(heading_rad)], dtype=np.float32)
            align = g["seg_dir"] @ h_vec  # [-1, 1]
            score = dist + 12.0 * (1.0 - align)
        else:
            score = dist

        idx = int(np.argmin(score))
        seg_t = float(t[idx])
        arc_prog = float((g["cum_len"][idx] + seg_t * g["seg_len"][idx]) / g["total_len"])
        return idx, seg_t, arc_prog
