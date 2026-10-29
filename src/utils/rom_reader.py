"""Game-agnostic helpers for reading structured data out of a ROM image.

Nothing in here knows about Super Mario Kart. A game-specific module describes
*where* data lives (see smk_rom_tables.py); this module knows *how* to read it.

To pull out a new kind of data:
    1. describe one record with a RecordLayout (struct format + field names),
    2. list where each instance lives in a RomTable (key -> (address, length in bytes)),
    3. call table.read(rom, key) or table.read_all(rom).
"""
from __future__ import annotations

import struct
from collections import namedtuple
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping

COPIER_HEADER_SIZE = 0x200  # some .smc/.sfc dumps carry a 512-byte copier header


class Rom:
    """Read-only ROM image.

    Addresses are offsets into the *headerless* ROM, which is what ROM-hacking docs use.
    A copier header, if present, is detected from the file size and skipped.
    """

    def __init__(self, data: bytes, header_size: int | None = None):
        if header_size is None:
            header_size = COPIER_HEADER_SIZE if len(data) % 0x400 == COPIER_HEADER_SIZE else 0
        self.header_size = header_size
        self._data = bytes(data[header_size:])

    @classmethod
    def load(cls, path, header_size: int | None = None) -> "Rom":
        """Load a ROM from disk. Repeated calls with the same arguments reuse the parsed image."""
        return _load(str(Path(path).resolve()), header_size)

    def __len__(self) -> int:
        return len(self._data)

    def read(self, address: int, length: int) -> bytes:
        if address < 0 or length < 0 or address + length > len(self._data):
            raise ValueError(
                f"read of {length} bytes at 0x{address:X} is outside the ROM (size 0x{len(self._data):X})"
            )
        return self._data[address:address + length]

    def u8(self, address: int) -> int:
        return self.read(address, 1)[0]

    def u16(self, address: int) -> int:
        return int.from_bytes(self.read(address, 2), "little")

    def u24(self, address: int) -> int:
        return int.from_bytes(self.read(address, 3), "little")


@lru_cache(maxsize=None)
def _load(path: str, header_size: int | None) -> Rom:
    with open(path, "rb") as f:
        return Rom(f.read(), header_size)


@dataclass(frozen=True)
class RecordLayout:
    """One fixed-size binary record.

    fmt     struct format string, little-endian recommended, e.g. "<BBB"
    fields  one name per value in fmt
    """
    name: str
    fmt: str
    fields: tuple[str, ...]

    def __post_init__(self):
        n_values = len(struct.unpack(self.fmt, bytes(struct.calcsize(self.fmt))))
        if n_values != len(self.fields):
            raise ValueError(f"{self.name}: format '{self.fmt}' has {n_values} values but {len(self.fields)} field names")

    @property
    def size(self) -> int:
        return struct.calcsize(self.fmt)


def read_records(rom: Rom, address: int, length: int, layout: RecordLayout) -> tuple:
    """Read `length` bytes at `address` as a tuple of `layout` records.

    Raises if the length isn't a whole number of records, so a wrong record size
    fails loudly instead of silently misaligning everything after the first entry.
    """
    if length % layout.size:
        raise ValueError(
            f"{length} bytes at 0x{address:X} is not a whole number of {layout.size}-byte '{layout.name}' records"
        )
    record = namedtuple(layout.name, layout.fields)
    return tuple(record(*values) for values in struct.iter_unpack(layout.fmt, rom.read(address, length)))


@dataclass(frozen=True, eq=False)
class RomTable:
    """A family of same-layout record lists, one per key (e.g. one list per course).

    entries  key -> (address, length in bytes)
    """
    name: str
    layout: RecordLayout
    entries: Mapping[int, tuple[int, int]]

    def read(self, rom: Rom, key: int) -> tuple:
        address, length = self.entries[key]
        return read_records(rom, address, length, self.layout)

    def read_all(self, rom: Rom) -> dict[int, tuple]:
        return {key: self.read(rom, key) for key in self.entries}
