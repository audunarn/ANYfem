"""The lines of the Intersections view beside a saved project, so that an opened project shows them at once.

Display only.  The file belongs to one state of the model, named by its hash; for any other state, and when anything is
wrong with it, it does not count.  It holds the crossings alone: plate edges are taken from the opened model.  A project may
come from somewhere else, so nothing here trusts the contents, and neither saving nor opening a project can fail over it.
"""
from __future__ import annotations

import json
import zipfile
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from .artifacts import ArtifactStore, _atomic_plain_destination

SCHEMA = "anyfem.intersection-lines.1"
SIZE_LIMIT = 64 * 1024 * 1024                   # our largest model needs less than 1 MB
_LINES = ("plate_lines", "beam_lines", "unknown_edges")
_POINTS = ("points", "plate_points")


def lines_file(project_path) -> Path:
    return ArtifactStore(project_path).root / "intersections.npz"


def save_lines(project_path, model_hash: str, found) -> bool:
    """Write the finished lines of this model state; False when that was not possible."""
    header = {"schema": SCHEMA, "model_hash": model_hash, "complete": bool(found.complete), "note": found.note}
    arrays = {"header": np.frombuffer(json.dumps(header).encode("utf-8"), dtype=np.uint8)}
    for name in _LINES:
        lines = [np.asarray(line, dtype=np.float64).reshape(-1, 3) for line in getattr(found, name)]
        arrays[name] = np.concatenate(lines) if lines else np.empty((0, 3))
        arrays[name + "_sizes"] = np.array([len(line) for line in lines], dtype=np.int64)
    for name in _POINTS:
        arrays[name] = np.asarray(getattr(found, name), dtype=np.float64).reshape(-1, 3)
    destination = lines_file(project_path)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with _atomic_plain_destination(destination) as temporary:
            with open(temporary, "wb") as stream:
                np.savez(stream, **arrays)
    except OSError:
        return False
    return True


def load_lines(project_path, model_hash: str, shared):
    """The saved lines for this model state on top of ``shared`` (its shared edges), or None."""
    path = lines_file(project_path)
    try:
        with zipfile.ZipFile(path) as archive:
            if sum(item.file_size for item in archive.infolist()) > SIZE_LIMIT:
                return None
        with np.load(path, allow_pickle=False) as data:
            header = json.loads(data["header"].tobytes().decode("utf-8"))
            if header["schema"] != SCHEMA or header["model_hash"] != model_hash:
                return None
            values = {name: _points(data[name]) for name in _LINES + _POINTS}
            for name in _LINES:
                sizes = data[name + "_sizes"]
                if sizes.dtype != np.int64 or sizes.ndim != 1 or np.any(sizes < 2) or sizes.sum() != len(values[name]):
                    return None
                values[name] = tuple(np.split(values[name], np.cumsum(sizes)[:-1])) if len(sizes) else ()
            complete, note = header["complete"], header["note"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, MemoryError, EOFError,
            NotImplementedError, RuntimeError, zipfile.BadZipFile, zlib.error):
        return None
    if type(complete) is not bool or type(note) is not str:
        return None
    return replace(shared, complete=complete, note=note, **values)


def _points(array):
    if array.dtype != np.float64 or array.ndim != 2 or array.shape[1] != 3 or not np.all(np.isfinite(array)):
        raise ValueError("not a list of points")
    return array
