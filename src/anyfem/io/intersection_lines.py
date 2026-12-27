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
import os
from dataclasses import replace
from pathlib import Path
from stat import S_ISREG

import numpy as np

from .artifacts import ArtifactStore, _atomic_plain_destination

MAGIC, MAGIC_1 = b"ANYfem intersection lines 2\n", b"ANYfem intersection lines 1\n"
SIZE_LIMIT = 4 * 1024 * 1024                    # our largest model needs less than 1 MB
HEADER_LIMIT = 64 * 1024
# A window draws them while the project opens: so many lines and single points, and so many points of all lines.
# Our largest models have about 1,500 lines with 3,000 points.
LINES_LIMIT, POINTS_LIMIT = 10_000, 50_000
_LINES = ("plate_lines", "beam_lines", "unknown_edges", "approximate_plate_lines", "approximate_beam_lines")
_POINTS = ("points", "plate_points", "approximate_points", "approximate_plate_points")
_FIELDS = {MAGIC: (_LINES, _POINTS), MAGIC_1: (_LINES[:3], _POINTS[:2])}          # version 1 had no approximate crossings
LARGEST = 1e15                                  # of a coordinate: the viewer calculates in float32
_START = len(MAGIC) + 32                        # what the checksum covers


def lines_key(project):
    """What the lines depend on.  The geometry object itself is kept, so its identity cannot be reused."""
    return project.geometry, int(project.geometry.revision), frozenset(project.edge_sections)


def same_lines(key, other) -> bool:
    return key is not None and other is not None and key[0] is other[0] and key[1:] == other[1:]


class SavedLines:
    """The lines beside the open project: where they are, and for which states of the model they are right."""

    def __init__(self, path, model_hash, project):
        self.path, self.model_hash = path, model_hash
        self.key, self.states = lines_key(project), {model_hash}

    def follow(self, project, model_hash) -> bool:
        """Whether the lines are those of this state, asked after each edit: nothing was edited that moves a line, or it was undone."""
        key = lines_key(project)
        if same_lines(self.key, key):
            self.states.add(model_hash)
        elif model_hash in self.states:
            self.key = key
        else:
            return False
        return True

    def exists(self) -> bool:
        return lines_file(self.path).is_file()

    def load(self, project, model_hash, shared):
        return load_lines(self.path, self.model_hash, shared) if self.follow(project, model_hash) else None


def lines_file(project_path) -> Path:
    return ArtifactStore(project_path).root / "intersections.lines"


def save_lines(project_path, model_hash: str, found) -> bool:
    """Write the finished lines of this model state; False when that was not possible."""
    lines = [line for name in _LINES for line in getattr(found, name)]
    single = sum(len(getattr(found, name)) for name in _POINTS)
    if len(lines) + single > LINES_LIMIT or sum(map(len, lines)) + single > POINTS_LIMIT:
        return False
    sizes, points, counts = [], [], {}
    for name in _LINES + _POINTS:
        lines = getattr(found, name) if name in _LINES else [getattr(found, name)]
        lines = [np.asarray(line, dtype="<f8").reshape(-1, 3) for line in lines]
        sizes += map(len, lines)
        points += lines
        counts[name] = len(lines)
    if min(map(len, points[:-len(_POINTS)]), default=2) < 2 or not all(np.all(np.abs(line) <= LARGEST) for line in points):   # not read
        return False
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
        # Opening a pipe would wait for its other end; what is looked at is the file that is open, not its name.
        file = os.open(lines_file(project_path), os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0))
        try:
            if not S_ISREG(os.fstat(file).st_mode):
                return None
            with os.fdopen(file, "rb", closefd=False) as stream:
                data = stream.read(SIZE_LIMIT + 1)
        finally:
            os.close(file)
        values = None if len(data) > SIZE_LIMIT else _read(data, model_hash)
    except (OSError, ValueError, KeyError, TypeError, RecursionError, MemoryError):
        return None
    return None if values is None else replace(shared, **values)


def _read(data, model_hash):
    rest, fields = data[_START:], _FIELDS.get(data[:len(MAGIC)])
    if fields is None or data[len(MAGIC):_START] != hashlib.sha256(rest).digest():
        return None
    length = int.from_bytes(rest[:8], "little")
    if not 0 < length <= min(HEADER_LIMIT, len(rest) - 8):
        return None
    header = json.loads(rest[8:8 + length].decode("utf-8"))
    if type(header) is not dict or header["model_hash"] != model_hash:
        return None
    line_names, point_names = fields
    counts, room = [header[name] for name in line_names], (len(rest) - 8 - length) // 8
    if type(header["complete"]) is not bool or type(header["note"]) is not str or not all(
            type(count) is int and 0 <= count <= room for count in counts):
        return None
    number = sum(counts) + len(point_names)
    if number > min(room, LINES_LIMIT + len(point_names)):
        return None
    sizes = np.frombuffer(rest, dtype="<i8", count=number, offset=8 + length)
    points = np.frombuffer(rest[8 + length + 8 * number:], dtype="<f8")
    # Each size first: a sum of any sizes could overflow.
    if (len(points) > 3 * POINTS_LIMIT or np.any(sizes < 0) or np.any(sizes > len(points)) or np.any(sizes[:sum(counts)] < 2)
            or 3 * int(sizes.sum()) != len(points) or sum(counts) + int(sizes[-len(point_names):].sum()) > LINES_LIMIT
            or not np.all(np.abs(points) <= LARGEST)):          # also not finite
        return None
    lines = np.split(points.astype(float).reshape(-1, 3), np.cumsum(sizes)[:-1])
    values = {"complete": header["complete"], "note": header["note"]}
    for name, count in zip(line_names, counts):
        values[name], lines = tuple(lines[:count]), lines[count:]
    return {**values, **dict(zip(point_names, lines))}
