"""The lines of the Intersections view beside a saved project, so that an opened project shows them at once.

Display only.  The file belongs to one state of the model, named by its hash; for any other state, and when anything is
wrong with it, it does not count.  It holds the crossings alone: plate edges are taken from the opened model.  A project may
come from somewhere else, so nothing here trusts the contents, and neither saving nor opening a project can fail over it.

The file is ``MAGIC``, the SHA-256 of the rest, the length of a JSON header, the header, the number of points of every line
(int64) and all points (float64).  Nothing in it is unpacked, so reading costs no more than its size, which is limited.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .artifacts import ArtifactStore, _atomic_plain_destination

MAGIC = b"ANYfem intersection lines 1\n"
SIZE_LIMIT = 16 * 1024 * 1024                   # our largest model needs less than 1 MB
HEADER_LIMIT = 64 * 1024
_LINES = ("plate_lines", "beam_lines", "unknown_edges")
_POINTS = ("points", "plate_points")
_START = len(MAGIC) + 32                        # what the checksum covers


def lines_file(project_path) -> Path:
    return ArtifactStore(project_path).root / "intersections.lines"


def save_lines(project_path, model_hash: str, found) -> bool:
    """Write the finished lines of this model state; False when that was not possible."""
    sizes, points, counts = [], [], {}
    for name in _LINES + _POINTS:
        lines = getattr(found, name) if name in _LINES else [getattr(found, name)]
        lines = [np.asarray(line, dtype="<f8").reshape(-1, 3) for line in lines]
        sizes += map(len, lines)
        points += lines
        counts[name] = len(lines)
    header = json.dumps({"model_hash": model_hash, "complete": bool(found.complete), "note": found.note,
                         **{name: counts[name] for name in _LINES}}).encode("utf-8")
    rest = b"".join((len(header).to_bytes(8, "little"), header, np.array(sizes, dtype="<i8").tobytes(),
                     *(line.tobytes() for line in points)))
    if len(header) > HEADER_LIMIT or _START + len(rest) > SIZE_LIMIT:
        return False
    destination = lines_file(project_path)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with _atomic_plain_destination(destination) as temporary:
            Path(temporary).write_bytes(MAGIC + hashlib.sha256(rest).digest() + rest)
    except OSError:
        return False
    return True


def load_lines(project_path, model_hash: str, shared):
    """The saved lines for this model state on top of ``shared`` (its shared edges), or None."""
    try:
        with open(lines_file(project_path), "rb") as stream:
            data = stream.read(SIZE_LIMIT + 1)
        values = None if len(data) > SIZE_LIMIT else _read(data, model_hash)
    except (OSError, ValueError, KeyError, TypeError, RecursionError, MemoryError):
        return None
    return None if values is None else replace(shared, **values)


def _read(data, model_hash):
    rest = data[_START:]
    if not data.startswith(MAGIC) or data[len(MAGIC):_START] != hashlib.sha256(rest).digest():
        return None
    length = int.from_bytes(rest[:8], "little")
    if not 0 < length <= min(HEADER_LIMIT, len(rest) - 8):
        return None
    header = json.loads(rest[8:8 + length].decode("utf-8"))
    if type(header) is not dict or header["model_hash"] != model_hash:
        return None
    counts, room = [header[name] for name in _LINES], (len(rest) - 8 - length) // 8
    if type(header["complete"]) is not bool or type(header["note"]) is not str or not all(
            type(count) is int and 0 <= count <= room for count in counts):
        return None
    number = sum(counts) + len(_POINTS)
    if number > room:
        return None
    sizes = np.frombuffer(rest, dtype="<i8", count=number, offset=8 + length)
    points = np.frombuffer(rest[8 + length + 8 * number:], dtype="<f8")
    # Each size first: a sum of any sizes could overflow.
    if (np.any(sizes < 0) or np.any(sizes > len(points)) or np.any(sizes[:sum(counts)] < 2)
            or 3 * int(sizes.sum()) != len(points) or not np.all(np.isfinite(points))):
        return None
    lines = np.split(points.astype(float).reshape(-1, 3), np.cumsum(sizes)[:-1])
    values = {"complete": header["complete"], "note": header["note"]}
    for name, count in zip(_LINES, counts):
        values[name], lines = tuple(lines[:count]), lines[count:]
    return {**values, **dict(zip(_POINTS, lines))}
