"""Lines of the Intersections view beside a saved project."""
import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from anyfem.document import DocumentSession
from anyfem.io.intersection_lines import _LINES, _POINTS, LINES_LIMIT, MAGIC, MAGIC_1, POINTS_LIMIT, SIZE_LIMIT, lines_file, load_lines, save_lines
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
    for name in (*_LINES, "plate_edges"):
        one, two = getattr(first, name), getattr(second, name)
        assert len(one) == len(two) and all(np.array_equal(a, b) for a, b in zip(one, two))
    assert all(np.array_equal(getattr(first, name), getattr(second, name)) for name in _POINTS)


def test_an_opened_project_has_the_lines_it_was_saved_with(model, tmp_path):
    found = geometry_intersections(model); assert found.plate_lines and found.beam_lines and len(found.points)
    path = save_project(model, tmp_path / "model.anyfem"); assert save_lines(path, DocumentSession(model).revision.model_hash, found)
    opened = load_project(path)
    same(load_lines(path, DocumentSession(opened).revision.model_hash, topology_intersections(opened)), found)


def test_curved_unknown_and_empty_lines_survive(model, tmp_path):
    shared, curve = topology_intersections(model), np.linspace(0, 1, 99).reshape(33, 3)
    for found in (replace(shared, plate_lines=(curve, curve[:2] + .1), unknown_edges=(curve,), complete=False, note="æøå: face 6"),
                  replace(shared, approximate_plate_lines=(curve, curve[:2]), approximate_beam_lines=(curve[3:7],), complete=False,
                          approximate_points=curve[:3], approximate_plate_points=curve[5:6], points=curve[7:9]),
                  replace(shared, plate_lines=(), beam_lines=(), complete=True, note="")):
        assert save_lines(tmp_path / "m.anyfem", "hash", found)
        same(load_lines(tmp_path / "m.anyfem", "hash", shared), found)


def test_lines_of_another_state_do_not_count(model, tmp_path):
    save_lines(tmp_path / "m.anyfem", "before", geometry_intersections(model))
    assert load_lines(tmp_path / "m.anyfem", "after", topology_intersections(model)) is None
    assert load_lines(tmp_path / "other.anyfem", "before", topology_intersections(model)) is None


def parts(path):
    rest = lines_file(path).read_bytes()[len(MAGIC) + 32:]
    end = 8 + int.from_bytes(rest[:8], "little")
    header = json.loads(rest[8:end]); number = sum(header[name] for name in _LINES) + len(_POINTS)
    return header, np.frombuffer(rest, "<i8", number, end), np.frombuffer(rest[end + 8 * number:], "<f8")


def test_a_file_of_the_first_version_still_counts(model, tmp_path):
    """It has three kinds of lines and two of points: no approximate crossings, which were not calculated then."""
    path = tmp_path / "m.anyfem"; found, shared = geometry_intersections(model), topology_intersections(model); save_lines(path, "hash", found)
    header, sizes, points = parts(path); header = {k: v for k, v in header.items() if not k.startswith("approximate")}
    assert sizes[-2:].tolist() == [0, 0]
    rewritten(path, header, sizes[:-2], points, MAGIC_1); same(load_lines(path, "hash", shared), found)
    rewritten(path, header, sizes[:-2], points); assert load_lines(path, "hash", shared) is None
    rewritten(path, header, sizes, points, MAGIC_1); assert load_lines(path, "hash", shared) is None


def rewritten(path, header, sizes, points, magic=MAGIC):
    """The file with other contents and the right checksum, as somebody could make it."""
    header = header if isinstance(header, bytes) else json.dumps(header).encode()
    rest = len(header).to_bytes(8, "little") + header + np.asarray(sizes, "<i8").tobytes() + np.asarray(points, "<f8").tobytes()
    lines_file(path).write_bytes(magic + hashlib.sha256(rest).digest() + rest)


@pytest.mark.parametrize("change", [
    {"complete": 1}, {"note": None}, {"model_hash": "other"}, {"plate_lines": 0}, {"plate_lines": -1}, {"plate_lines": 1.0},
    {"plate_lines": True}, {"plate_lines": 10 ** 30}, {"beam_lines": 10 ** 6}, {"plate_lines": None}])
def test_a_header_with_wrong_contents_does_not_count(model, tmp_path, change):
    path = tmp_path / "m.anyfem"; shared = topology_intersections(model); save_lines(path, "hash", geometry_intersections(model))
    header, sizes, points = parts(path); rewritten(path, header, sizes, points); assert load_lines(path, "hash", shared) is not None
    rewritten(path, {**header, **change}, sizes, points); assert load_lines(path, "hash", shared) is None
    rewritten(path, {k: v for k, v in header.items() if k not in change}, sizes, points); assert load_lines(path, "hash", shared) is None


@pytest.mark.parametrize("header", [b"", b"[1, 2]", b"\xff{", b"[" * 60000, b"{}", b" " * 70000],
                         ids=["empty", "list", "no text", "deep", "no names", "long"])
def test_a_header_that_is_none_does_not_count(model, tmp_path, header):
    path = tmp_path / "m.anyfem"; save_lines(path, "hash", geometry_intersections(model)); _, sizes, points = parts(path)
    rewritten(path, header, sizes, points); assert load_lines(path, "hash", topology_intersections(model)) is None


def test_sizes_and_points_that_do_not_fit_do_not_count(tmp_path):
    shared, line = IntersectionSet(), np.arange(6.).reshape(2, 3)
    path = tmp_path / "m.anyfem"; save_lines(path, "hash", replace(shared, plate_lines=(line,) * 4)); header, sizes, points = parts(path)
    assert load_lines(path, "hash", shared) is not None and sizes.tolist() == [2, 2, 2, 2, 0, 0, 0, 0]
    for wrong in ([2 ** 62, 2 ** 62, 2 ** 62, 2 ** 62 + 8, 0, 0], [2, 2, 2, 1, 1, 0], [2, 2, 2, 3, -1, 0], [2, 2, 2, 4, 0, 0], [2, 2, 2, 0, 0, 2],
                  [2, 2, 2, 2, 0], [2, 2, 2, 2, 0, 0, 0]):
        rewritten(path, header, wrong + [0, 0], points); assert load_lines(path, "hash", shared) is None, wrong
    for wrong in (points[:-1], points[:-3], np.append(points, 1.), np.where(points == 3, np.nan, points), np.where(points == 3, np.inf, points), np.where(points == 3, 1e200, points),
                  np.where(points == 3, 1e16, points)):
        rewritten(path, header, sizes, wrong); assert load_lines(path, "hash", shared) is None


def test_lines_that_would_not_be_read_are_not_saved(tmp_path):
    path = tmp_path / "m.anyfem"; line = np.arange(6.).reshape(2, 3)
    for wrong in (1e16, np.nan):
        assert not save_lines(path, "hash", IntersectionSet((line, np.where(line == 3, wrong, line))))
    assert not save_lines(path, "hash", IntersectionSet((line, line[:1])))
    assert not lines_file(path).exists() and save_lines(path, "hash", IntersectionSet((line,)))


def test_a_damaged_or_huge_file_does_not_count(model, tmp_path):
    path = tmp_path / "m.anyfem"; shared = topology_intersections(model); save_lines(path, "hash", geometry_intersections(model))
    file = lines_file(path); good = file.read_bytes()
    for size in (0, 10, 70, len(good) // 2, len(good) - 1):
        file.write_bytes(good[:size]); assert load_lines(path, "hash", shared) is None
    for position in range(0, len(good), 13):
        file.write_bytes(good[:position] + bytes([good[position] ^ 255]) + good[position + 1:])
        assert load_lines(path, "hash", shared) is None
    file.unlink(); file.mkdir(); assert load_lines(path, "hash", shared) is None and not save_lines(path, "hash", shared)
    file.rmdir(); file.write_bytes(good); assert load_lines(path, "hash", shared) is not None
    header, sizes, points = parts(path); rewritten(path, header, sizes, np.zeros(SIZE_LIMIT // 8)); assert load_lines(path, "hash", shared) is None
    assert not save_lines(path, "hash", replace(shared, plate_lines=(np.zeros((SIZE_LIMIT // 24, 3)),)))
    assert not save_lines(path, "hash", replace(shared, note="x" * 70000))


def test_an_empty_set_is_a_result_too(tmp_path):
    assert save_lines(tmp_path / "m.anyfem", "hash", IntersectionSet())
    same(load_lines(tmp_path / "m.anyfem", "hash", IntersectionSet()), IntersectionSet())


def test_more_lines_than_a_window_can_draw_at_once_are_not_kept(tmp_path, monkeypatch):
    path, line = tmp_path / "m.anyfem", np.arange(6.).reshape(2, 3); shared = IntersectionSet()
    for many in (dict(plate_lines=(line,) * (LINES_LIMIT + 1)), dict(points=np.zeros((LINES_LIMIT + 1, 3))),
                 dict(beam_lines=(line,) * LINES_LIMIT, plate_points=np.zeros((1, 3)))):
        found = replace(shared, **many); assert not save_lines(path, "hash", found)
        with monkeypatch.context() as patch:
            patch.setattr("anyfem.io.intersection_lines.LINES_LIMIT", 10 ** 6); assert save_lines(path, "hash", found)
        assert load_lines(path, "hash", shared) is None
    assert save_lines(path, "hash", replace(shared, plate_lines=(line,) * LINES_LIMIT))
    assert len(load_lines(path, "hash", shared).plate_lines) == LINES_LIMIT


def test_only_an_ordinary_file_is_read_and_opening_it_never_waits(tmp_path, monkeypatch):
    """A pipe without a writer: it is opened without waiting, and what was opened is looked at, not what had the name before."""
    import os
    path = tmp_path / "m.anyfem"; save_lines(path, "hash", IntersectionSet()); assert load_lines(path, "hash", IntersectionSet()) is not None
    flags, true_open = [], os.open
    monkeypatch.setattr(os, "O_NONBLOCK", 1 << 30, raising=False)
    monkeypatch.setattr(os, "open", lambda name, flag, *rest: flags.append(flag) or true_open(name, flag & ~(1 << 30), *rest))
    assert load_lines(path, "hash", IntersectionSet()) is not None and flags[0] & 1 << 30
    looked = []; monkeypatch.setattr("anyfem.io.intersection_lines.S_ISREG", lambda mode: looked.append(mode))
    monkeypatch.setattr(os, "fdopen", lambda *given, **named: pytest.fail("read"))
    assert load_lines(path, "hash", IntersectionSet()) is None and looked


@pytest.mark.parametrize("broken", ["fstat", "S_ISREG", "fdopen"])
def test_no_file_stays_open_after_a_failed_reading(tmp_path, monkeypatch, broken):
    import os
    from anyfem.io import intersection_lines as module
    path = tmp_path / "m.anyfem"; assert save_lines(path, "hash", IntersectionSet())
    opened, open_file = [], os.open
    monkeypatch.setattr(os, "open", lambda *given: opened.append(open_file(*given)) or opened[-1])
    def fail(*given, **named):
        raise OSError("the network is gone")
    with monkeypatch.context() as patch:
        patch.setattr(module if broken == "S_ISREG" else os, broken, (lambda mode: False) if broken == "S_ISREG" else fail)
        assert load_lines(path, "hash", IntersectionSet()) is None
    [file] = opened
    with pytest.raises(OSError):
        os.fstat(file)
    assert load_lines(path, "hash", IntersectionSet()) is not None


@pytest.mark.skipif(not hasattr(__import__("os"), "mkfifo"), reason="no named pipes")
def test_a_pipe_in_place_of_the_file_does_not_stop_opening(tmp_path):
    import os
    import subprocess
    import sys
    path = tmp_path / "m.anyfem"; lines_file(path).parent.mkdir(parents=True); os.mkfifo(lines_file(path))
    code = "import sys; from anyfem.io.intersection_lines import load_lines; assert load_lines(sys.argv[1], 'hash', None) is None"
    subprocess.run([sys.executable, "-c", code, str(path)], check=True, timeout=120)


def test_lines_with_more_points_than_a_window_can_draw_at_once_are_not_kept(tmp_path, monkeypatch):
    path, shared = tmp_path / "m.anyfem", IntersectionSet()
    found = replace(shared, plate_lines=(np.zeros((POINTS_LIMIT + 1, 3)),)); assert not save_lines(path, "hash", found)
    with monkeypatch.context() as patch:
        patch.setattr("anyfem.io.intersection_lines.POINTS_LIMIT", 10 ** 6); assert save_lines(path, "hash", found)
    assert load_lines(path, "hash", shared) is None
    assert save_lines(path, "hash", replace(shared, plate_lines=(np.zeros((POINTS_LIMIT, 3)),))) and load_lines(path, "hash", shared)


def test_a_result_that_is_too_large_is_refused_before_it_is_copied(tmp_path):
    class Line:
        def __len__(self):
            return 2

        def __array__(self, *given, **named):
            pytest.fail("copied")
    for name in ("plate_lines", "beam_lines", "unknown_edges"):
        assert not save_lines(tmp_path / "m.anyfem", "hash", replace(IntersectionSet(), **{name: (Line(),) * (LINES_LIMIT + 1)}))
