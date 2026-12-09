"""Where Super Mario Kart keeps its data (addresses only; reading lives in rom_reader.py).

Sources: https://epicedit.stifu.fr/smk_doc/  (pack3.htm, pack3-trackd.htm, pack7-ai.htm)
"""
from __future__ import annotations

from functools import lru_cache

from .rom_reader import RecordLayout, Rom, RomTable

# Course ids follow the game's internal track order (the track map table at 0x1EB5B).
# This is an inference: pack7-ai.htm just says "following the track order", but the order
# lines up with the battle entries (the odd one out, Battle Course 3, comes first among the
# battle courses in that table). Check that RAM `course` uses this numbering in a real run.
COURSE_NAMES = {
    0: "Mario Circuit 3", 1: "Ghost Valley 2", 2: "Donut Plains 2", 3: "Bowser Castle 2",
    4: "Vanilla Lake 2", 5: "Rainbow Road", 6: "Koopa Beach 2", 7: "Mario Circuit 1",
    8: "Ghost Valley 3", 9: "Bowser Castle 3", 10: "Choco Island 2", 11: "Donut Plains 3",
    12: "Vanilla Lake 1", 13: "Koopa Beach 1", 14: "Mario Circuit 4", 15: "Mario Circuit 2",
    16: "Ghost Valley 1", 17: "Bowser Castle 1", 18: "Choco Island 1", 19: "Donut Plains 1",
    20: "Battle Course 3", 21: "Battle Course 4", 22: "Battle Course 1", 23: "Battle Course 2",
}

# course -> (zones address, targets address, targets length in bytes)   [pack7-ai.htm]
_AI_DATA = {
    0:  (0x60526, 0x6063F, 120),  # Mario Circuit 3
    1:  (0x606F3, 0x607C7, 135),  # Ghost Valley 2
    2:  (0x6084E, 0x6090B, 111),  # Donut Plains 2
    3:  (0x6097D, 0x60ABE, 198),  # Bowser Castle 2
    4:  (0x60B84, 0x60C16, 87),   # Vanilla Lake 2
    5:  (0x60C6D, 0x60D48, 138),  # Rainbow Road
    6:  (0x60DD2, 0x60E6E, 75),   # Koopa Beach 2
    7:  (0x60ECB, 0x60F5A, 90),   # Mario Circuit 1
    8:  (0x60FB4, 0x61093, 138),  # Ghost Valley 3
    9:  (0x6111D, 0x6121D, 153),  # Bowser Castle 3
    10: (0x612B6, 0x61348, 87),   # Choco Island 2
    11: (0x6139F, 0x61447, 105),  # Donut Plains 3
    12: (0x614B0, 0x61528, 69),   # Vanilla Lake 1
    13: (0x61573, 0x61626, 108),  # Koopa Beach 1
    14: (0x61692, 0x6175E, 123),  # Mario Circuit 4
    15: (0x617D9, 0x61883, 105),  # Mario Circuit 2
    16: (0x618EC, 0x6198E, 99),   # Ghost Valley 1
    17: (0x619F1, 0x61AA1, 105),  # Bowser Castle 1
    18: (0x61B0A, 0x61B96, 72),   # Choco Island 1
    19: (0x61BED, 0x61CA9, 111),  # Donut Plains 1
    20: (0x61DBF, 0x61E01, 39),   # Battle Course 3
    21: (0x61D1E, 0x61D83, 60),   # Battle Course 4
    22: (0x61D1E, 0x61D83, 60),   # Battle Course 1
    23: (0x61D1E, 0x61D83, 60),   # Battle Course 2
}

# The doc gives each target list's length in bytes but not the record format. Every length is a
# multiple of 3 (and many are odd, so 2-byte x/y pairs can't be right), hence 3-byte records are the
# working assumption: x, y, plus one byte whose meaning is unknown to me. If the points don't trace the
# track, this is the one line to change.
AI_TARGET = RecordLayout("AiTarget", "<BBB", ("x", "y", "extra"))

AI_TARGETS = RomTable(
    "ai_targets",
    AI_TARGET,
    {course: (targets, length) for course, (_zones, targets, length) in _AI_DATA.items()},
)

# Where each course's AI zone data starts (format not documented on the pages I read).
AI_ZONE_ADDRESSES = {course: zones for course, (zones, _targets, _length) in _AI_DATA.items()}

# Example of adding another table: lap line coordinates, 6 bytes per GP track (pack3.htm).
# Track order for this one is not stated unambiguously and the field meaning is unknown.
LAP_LINES = RomTable(
    "lap_lines",
    RecordLayout("LapLine", "<6B", tuple(f"b{i}" for i in range(6))),
    {track: (0x180D4 + 6 * track, 6) for track in range(20)},
)


@lru_cache(maxsize=None)
def load_ai_targets(rom_path) -> dict[int, tuple]:
    """course -> tuple of AiTarget(x, y, extra) in ROM units. Cached; treat as read-only."""
    return AI_TARGETS.read_all(Rom.load(rom_path))


def read_ai_zone_bytes(rom: Rom, course: int) -> bytes:
    """Raw zone bytes for a course, assuming they end where the target list begins."""
    zones, targets, _ = _AI_DATA[course]
    return rom.read(zones, targets - zones)
