"""Lines of the Intersections view beside a saved project."""
import json
import zipfile
from dataclasses import replace

import numpy as np
import pytest

from anyfem.document import DocumentSession
from anyfem.io.intersection_lines import lines_file, load_lines, save_lines
from anyfem.io.project_file import load_project, save_project
from anyfem.model.project import Project
from anyfem.presentation.intersections import IntersectionSet, geometry_intersections, topology_intersections

from test_internal_intersections import plate


@pytest.fixture
def model():
    project = Project("lines")
    plate(project, ((0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)))
    plate(project, ((2, -1, -1), (2, 5, -1), (2, 5, 1), (2, -1, 1)))
    geometry = project.geometry
    for points in (((1, 1, 0), (1, 3, 0)), ((3, 1, -1), (3, 1, 1))):
        geometry.add_member((geometry.add_line(*geometry.add_points(points)),))
    return project


def same(first, second):
    assert (first.complete, first.note, first.edge_ids, first.edge_seams) == (
        second.complete, second.note, second.edge_ids, second.edge_seams)
    for name in ("plate_lines", "beam_lines", "plate_edges", "unknown_edges"):
        one, two = getattr(first, name), getattr(second, name)
        assert len(one) == len(two) and all(np.array_equal(a, b) for a, b in zip(one, two))
    assert np.array_equal(first.points, second.points) and np.array_equal(first.plate_points, second.plate_points)


def test_an_opened_project_has_the_lines_it_was_saved_with(model, tmp_path):
    found = geometry_intersections(model); assert found.plate_lines and found.beam_lines and len(found.points)
    path = save_project(model, tmp_path / "model.anyfem"); assert save_lines(path, DocumentSession(model).revision.model_hash, found)
    opened = load_project(path)
    same(load_lines(path, DocumentSession(opened).revision.model_hash, topology_intersections(opened)), found)


def test_curved_unknown_and_empty_lines_survive(model, tmp_path):
    shared, curve = topology_intersections(model), np.linspace(0, 1, 99).reshape(33, 3)
    for found in (replace(shared, plate_lines=(curve, curve[:2] + .1), unknown_edges=(curve,), complete=False, note="æøå: face 6"),
                  replace(shared, plate_lines=(), beam_lines=(), complete=True, note="")):
        assert save_lines(tmp_path / "m.anyfem", "hash", found)
        same(load_lines(tmp_path / "m.anyfem", "hash", shared), found)


def test_lines_of_another_state_do_not_count(model, tmp_path):
    save_lines(tmp_path / "m.anyfem", "before", geometry_intersections(model))
    assert load_lines(tmp_path / "m.anyfem", "after", topology_intersections(model)) is None
    assert load_lines(tmp_path / "other.anyfem", "before", topology_intersections(model)) is None


def rewritten(path, **changes):
    with np.load(path) as data:
        arrays = dict(data)
    header = json.loads(arrays["header"].tobytes())
    for name, value in changes.items():
        if name in arrays:
            arrays[name] = value
        else:
            header[name] = value
    if "header" not in changes:
        arrays["header"] = np.frombuffer(json.dumps(header).encode(), dtype=np.uint8)
    with open(path, "wb") as stream:
        np.savez(stream, **arrays)


@pytest.mark.parametrize("change", [
    {"schema": "other"}, {"complete": 1}, {"note": None}, {"header": np.frombuffer(b"[1, 2]", dtype=np.uint8)},
    {"header": np.frombuffer(b"\xff{", dtype=np.uint8)}, {"header": np.frombuffer(b"[" * 100000, dtype=np.uint8)},
    {"plate_lines": np.zeros((2, 2))}, {"plate_lines": np.full((2, 3), np.nan)}, {"points": np.array(["a"])},
    {"plate_lines_sizes": np.array([1], dtype=np.int64)}, {"plate_lines_sizes": np.array([-5, 7], dtype=np.int64)},
    {"beam_lines_sizes": np.array([10**9], dtype=np.int64)}, {"points": np.array([{}], dtype=object)}])
def test_a_file_with_wrong_contents_does_not_count(model, tmp_path, change):
    path = tmp_path / "m.anyfem"; shared = topology_intersections(model); save_lines(path, "hash", geometry_intersections(model))
    assert load_lines(path, "hash", shared) is not None
    rewritten(lines_file(path), **change); assert load_lines(path, "hash", shared) is None


def test_a_damaged_or_huge_file_does_not_count(model, tmp_path, monkeypatch):
    path = tmp_path / "m.anyfem"; shared = topology_intersections(model); save_lines(path, "hash", geometry_intersections(model))
    file = lines_file(path); good = file.read_bytes()
    for size in (0, 10, len(good) // 2, len(good) - 30):
        file.write_bytes(good[:size]); assert load_lines(path, "hash", shared) is None
    changed = 0
    for position in range(0, len(good), 97):
        file.write_bytes(good[:position] + bytes([good[position] ^ 255]) + good[position + 1:])
        load_lines(path, "hash", shared); changed += 1               # nothing is raised
    assert changed > 20
    file.unlink(); file.mkdir(); assert load_lines(path, "hash", shared) is None and not save_lines(path, "hash", shared)
    file.rmdir(); file.write_bytes(good); assert load_lines(path, "hash", shared) is not None
    with zipfile.ZipFile(file, "a", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("more.npy", bytes(65 * 1024 * 1024))
    assert file.stat().st_size < 1024 * 1024 and load_lines(path, "hash", shared) is None


def test_an_empty_set_is_a_result_too(tmp_path):
    assert save_lines(tmp_path / "m.anyfem", "hash", IntersectionSet())
    same(load_lines(tmp_path / "m.anyfem", "hash", IntersectionSet()), IntersectionSet())
