"""Waypoint maths on top of ROM-derived track data. No gym, no ROM parsing."""
from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence


class TrackWaypoints:
    """Per-course waypoint list plus the geometry the wrappers need.

    targets       course_id -> sequence of records with .x and .y (see smk_rom_tables.load_ai_targets)
    scale         ROM units -> units of kart1_X / kart1_Y. Unverified (8 = "tiles to pixels");
                  find the right value with diagnose_alignment().
    index_offset  which waypoint is "next" for a given current_checkpoint
                  (0 -> targets[cp], 1 -> targets[cp + 1]). Also found by diagnose_alignment().
    angle_sign / angle_offset
                  fix the heading convention if the relative angle isn't ~0 when the kart drives
                  straight at the target (angle_sign=-1 flips direction, angle_offset is radians).
    """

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

    def has_course(self, course: int) -> bool:
        return len(self._points.get(course, ())) > 0

    def count(self, course: int) -> int:
        return len(self._points.get(course, ()))

    def target(self, course: int, checkpoint: int, ahead: int = 0) -> tuple[float, float]:
        """Waypoint `ahead` steps past the current one, wrapping around the lap."""
        points = self._points[course]
        return points[(checkpoint + self.index_offset + ahead) % len(points)]

    def heading_to_angle(self, heading: float) -> float:
        """Kart heading byte (0-255 covers a full turn, so divide by 256) -> radians."""
        return self.angle_sign * heading / 256.0 * 2.0 * math.pi + self.angle_offset

    def relative_angle(self, kart_x: float, kart_y: float, heading: float, tx: float, ty: float) -> float:
        """Angle from the kart's facing to the target, in [-pi, pi). 0 = straight ahead."""
        to_target = math.atan2(ty - kart_y, tx - kart_x)
        diff = to_target - self.heading_to_angle(heading)
        return (diff + math.pi) % (2.0 * math.pi) - math.pi


def diagnose_alignment(targets: Mapping[int, Sequence],
                       samples: Iterable[tuple[int, int, float, float]],
                       scales: Sequence[float] = (0.25, 0.5, 1, 2, 4, 8, 16),
                       offsets: Sequence[int] = range(-3, 4)) -> list[tuple[float, float, int]]:
    """Find which (scale, index_offset) makes the ROM waypoints line up with the real kart.

    samples  (course, current_checkpoint, kart1_X, kart1_Y) recorded at the moment
             current_checkpoint increments, over a clean lap or two.
    Returns  [(mean_distance, scale, index_offset), ...] best first. A clear winner with a small mean
             distance (a few tens of units) means the parsing is right; if everything is large and
             similar, the record layout or the course numbering is wrong.
    """
    samples = list(samples)
    results = []
    for scale in scales:
        for offset in offsets:
            wp = TrackWaypoints(targets, scale=scale, index_offset=offset)
            dists = [
                math.hypot(wp.target(course, cp)[0] - x, wp.target(course, cp)[1] - y)
                for course, cp, x, y in samples
            ]
            results.append((sum(dists) / len(dists), scale, offset))
    return sorted(results)
