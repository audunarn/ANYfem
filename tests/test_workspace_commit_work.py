"""Plain workspace commits: one canonical serialization, same observable result."""
from copy import deepcopy

import pytest

import anyfem.io.project_file as project_file
from anyfem.document import DocumentSession
from anyfem.model.project import Project
from anyfem.presentation.workspace import store_presentation, store_workspace


def counting(monkeypatch):
    calls = []
    real = project_file.project_to_dict

    def counted(project):
        calls.append(1)
        return real(project)

    monkeypatch.setattr(project_file, "project_to_dict", counted)
    return calls


def general(session, record, label="Presentation settings"):
    store_presentation(session, lambda state: state.update(workspace=record), label)


def observable(session):
    r = session.revision
    return (deepcopy(session.project.presentation), r.document_hash, r.model_hash,
            r.sequence, r.label, session.dirty, session._transaction_depth)


def twin_sessions():
    """Two sessions whose projects serialize identically (same document id)."""
    first, second = Project(), Project()
    second.document_id = first.document_id
    return DocumentSession(first), DocumentSession(second)


def test_first_and_later_commit_serialize_once_each(monkeypatch):
    session = DocumentSession(Project())
    calls = counting(monkeypatch)
    store_workspace(session, {"appearance": {"opacity": .5}})
    assert len(calls) == 1
    store_workspace(session, {"appearance": {"opacity": .25}})
    assert len(calls) == 2
    assert session.project.presentation == {"version": 1, "workspace": {"appearance": {"opacity": .25}}}


def test_equivalent_to_general_transaction_including_hashes_and_format():
    records = [{"a": [1, 2.5, None], "b": {"c": "d"}}, {"a": 3}]
    fast, slow = twin_sessions()
    initial_model_hash = fast.revision.model_hash
    for record in records:
        store_workspace(fast, deepcopy(record), "Label")
        general(slow, deepcopy(record), "Label")
        assert observable(fast) == observable(slow)
    assert fast.project.presentation is not slow.project.presentation
    assert project_file.project_to_dict(fast.project)["anyfem"]["format"] == 16
    assert fast.revision.model_hash == initial_model_hash


def test_other_presentation_members_are_kept_and_input_is_not_aliased():
    project = Project()
    project.presentation = {"version": 1, "views": {"v": {"x": 1}}, "annotations": [{"group": "g"}]}
    session = DocumentSession(project)
    record = {"k": [1]}
    store_workspace(session, record)
    record["k"].append(2)
    assert project.presentation["workspace"] == {"k": [1]}
    assert project.presentation["views"] == {"v": {"x": 1}}
    assert project.presentation["annotations"] == [{"group": "g"}]


def test_saved_baseline_and_dirty_match_general_route():
    fast, slow = twin_sessions()
    store_workspace(fast, {"a": 1}); general(slow, {"a": 1})
    assert fast.dirty and slow.dirty
    fast.mark_saved(); slow.mark_saved()
    store_workspace(fast, {"a": 1}); general(slow, {"a": 1})
    assert fast.dirty == slow.dirty is False
    store_workspace(fast, {"a": 2})
    assert fast.dirty


@pytest.mark.parametrize("bad", [{"x": float("nan")}, {"x": object()}, {"x": {1, 2}}])
def test_invalid_record_rolls_back_with_general_error(bad):
    session = DocumentSession(Project())
    store_workspace(session, {"ok": 1})
    before = observable(session)
    with pytest.raises((ValueError, TypeError)):
        store_workspace(session, bad)
    assert observable(session) == before


def spy_replace(monkeypatch):
    """Record every use of the one-serialization route (class level, so it never
    makes a session ineligible by itself)."""
    used = []
    real = DocumentSession._replace_presentation

    def spy(self, *args, **kwargs):
        used.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(DocumentSession, "_replace_presentation", spy)
    return used


def test_failed_revision_restores_previous_presentation(monkeypatch):
    session = DocumentSession(Project())
    store_workspace(session, {"ok": 1})
    before = observable(session)
    original = session.project.presentation
    used = spy_replace(monkeypatch)

    def boom(self, **_):
        raise RuntimeError("refused")

    monkeypatch.setattr(DocumentSession, "_make_revision", boom)
    with pytest.raises(RuntimeError):
        store_workspace(session, {"ok": 2})
    assert used == [1]                      # the optimized route really ran
    assert session.project.presentation is original
    assert observable(session) == before


def test_failed_revision_on_general_route_restores_equal_presentation(monkeypatch):
    session = DocumentSession(Project())
    store_workspace(session, {"ok": 1})
    before = observable(session)
    used = spy_replace(monkeypatch)

    def boom(**_):
        raise RuntimeError("refused")

    monkeypatch.setattr(session, "_make_revision", boom)   # instance override
    with pytest.raises(RuntimeError):
        store_workspace(session, {"ok": 2})
    assert used == []                       # general route; identity may be rebuilt
    assert observable(session) == before


def test_direct_mutation_before_commit_is_serialized_and_hashed():
    session = DocumentSession(Project())
    store_workspace(session, {"a": 1})
    session.project.presentation["views"] = {"direct": {"n": 1}}
    store_workspace(session, {"a": 2})
    assert session.project.presentation == {
        "version": 1, "views": {"direct": {"n": 1}}, "workspace": {"a": 2}}
    assert session.revision.document_hash == DocumentSession(session.project).revision.document_hash


@pytest.mark.parametrize("old", [{"version": 2}, {"version": 1, "junk": 1}, {"version": 1, "views": []},
                                 [1], "text"])
def test_invalid_old_state_uses_general_route_and_leaves_state(old):
    project = Project()
    session = DocumentSession(project)
    project.presentation = old
    with pytest.raises(Exception):
        store_workspace(session, {"a": 1})
    assert project.presentation == old
    assert session._transaction_depth == 0


def test_read_only_session_refuses_and_keeps_state():
    project = Project()
    session = DocumentSession(project)
    session.read_only = True
    with pytest.raises(PermissionError):
        store_workspace(session, {"a": 1})
    assert project.presentation == {} and not session.dirty


def test_listeners_see_committed_revision_at_depth_one_and_errors_are_isolated():
    session = DocumentSession(Project())
    seen = []

    def bad(revision):
        seen.append((revision.id, session._transaction_depth, deepcopy(session.project.presentation)))
        raise RuntimeError("observer")

    session.add_listener(bad)
    store_workspace(session, {"a": 1})
    assert seen == [(session.revision.id, 1, {"version": 1, "workspace": {"a": 1}})]
    assert session._transaction_depth == 0 and session.dirty


def test_listener_nested_commit_and_transaction_use_nested_semantics():
    session = DocumentSession(Project())
    sequences = []

    def listener(revision):
        sequences.append(revision.sequence)
        if len(sequences) == 1:
            store_workspace(session, {"nested": 1})   # depth 1 -> general nested route
            with session.transaction("inner"):
                pass

    session.add_listener(listener)
    store_workspace(session, {"outer": 1})
    assert sequences == [1]
    assert session.revision.sequence == 1
    assert session.project.presentation["workspace"] == {"nested": 1}
    assert session._transaction_depth == 0


def test_write_inside_open_transaction_is_not_optimized(monkeypatch):
    session = DocumentSession(Project())
    calls = counting(monkeypatch)
    with session.transaction("outer", solver_affecting=False):
        store_workspace(session, {"a": 1})
        assert session.revision.sequence == 0
    assert session.revision.sequence == 1
    assert len(calls) == 2  # the general transaction's rollback copy and the single revision


def test_general_callback_contract_is_unchanged(monkeypatch):
    session = DocumentSession(Project())
    calls = counting(monkeypatch)
    store_presentation(session, lambda state: state.setdefault("views", {}).update(v={"a": 1}))
    assert len(calls) == 2
    assert session.project.presentation == {"version": 1, "views": {"v": {"a": 1}}}


@pytest.mark.parametrize("old", [
    {"version": 1, "workspace": []},
    {"version": 1, "workspace": {"x": float("nan")}},
    {"version": 1, "workspace": {"x": float("inf")}},
    {"version": 1, "annotations": {}},
    {"version": 3},
])
def test_invalid_old_presentation_is_refused_and_not_overwritten(monkeypatch, old):
    project = Project()
    session = DocumentSession(project)
    project.presentation = old                       # direct assignment after the session started
    used = spy_replace(monkeypatch)
    snapshot = repr(old)
    with pytest.raises(ValueError):
        store_workspace(session, {"a": 1})
    assert used == []                                # nothing was swapped in
    assert repr(project.presentation) == snapshot    # nan-safe comparison
    assert session._transaction_depth == 0 and not session.dirty
    assert session.revision.sequence == 0


def test_plain_session_uses_optimized_route(monkeypatch):
    used = spy_replace(monkeypatch)
    session = DocumentSession(Project())
    store_workspace(session, {"a": 1})
    assert used == [1]


def test_exact_tuples_take_optimized_route_and_match_general_route(monkeypatch):
    """Tuples (contour levels from parse_numeric_sequence) are ordinary JSON input."""
    used = spy_replace(monkeypatch)
    record = {"contours": {"mode": "Banded", "levels": (1.0, 2.5, (3, None)), "threshold": None}}
    fast, slow = twin_sessions()
    calls = counting(monkeypatch)
    store_workspace(fast, record, "Label")
    assert used == [1] and len(calls) == 1
    general(slow, deepcopy(record), "Label")
    assert observable(fast) == observable(slow)
    levels = fast.project.presentation["workspace"]["contours"]["levels"]
    assert levels == [1.0, 2.5, [3, None]] and type(levels) is list and type(levels[2]) is list
    assert record["contours"]["levels"][0] == 1.0 and type(record["contours"]["levels"]) is tuple


def test_tuple_in_valid_old_presentation_is_normalized_on_optimized_route(monkeypatch):
    used = spy_replace(monkeypatch)
    project = Project()
    session = DocumentSession(project)
    project.presentation = {"version": 1, "views": {"v": {"p": (1, 2)}}}
    store_workspace(session, {"a": (3,)})
    assert used == [1]
    assert project.presentation == {"version": 1, "views": {"v": {"p": [1, 2]}}, "workspace": {"a": [3]}}


def test_tuple_with_non_finite_or_foreign_items_is_not_optimized(monkeypatch):
    used = spy_replace(monkeypatch)
    session = DocumentSession(Project())
    for bad in ({"a": (1, float("nan"))}, {"a": (object(),)}, {"a": ({1, 2},)}):
        before = observable(session)
        with pytest.raises((ValueError, TypeError)):
            store_workspace(session, bad)
        assert observable(session) == before
    assert used == []


def test_tuple_subclasses_use_general_route(monkeypatch):
    from collections import namedtuple
    used = spy_replace(monkeypatch)
    Levels = namedtuple("Levels", "low high")

    class Sub(tuple):
        pass

    session = DocumentSession(Project())
    store_workspace(session, {"a": Levels(1, 2)})
    store_workspace(session, {"a": Sub((3, 4))})
    assert used == []
    assert session.project.presentation["workspace"] == {"a": [3, 4]}


def test_subclass_with_hooks_uses_general_route(monkeypatch):
    used = spy_replace(monkeypatch)
    hooked = []

    class Hooked(DocumentSession):
        def _make_revision(self, **kwargs):
            hooked.append(1)
            return super()._make_revision(**kwargs)

    session = Hooked(Project())
    hooked.clear()
    store_workspace(session, {"a": 1})
    assert used == [] and hooked == [1]
    assert session.project.presentation["workspace"] == {"a": 1}


def test_instance_override_of_commit_uses_general_route(monkeypatch):
    used = spy_replace(monkeypatch)
    session = DocumentSession(Project())
    seen = []
    real = session._commit

    def commit(revision, **kwargs):
        seen.append(revision.sequence)
        return real(revision, **kwargs)

    session._commit = commit
    store_workspace(session, {"a": 1})
    assert used == [] and seen == [1]


def test_custom_containers_use_general_route(monkeypatch):
    used = spy_replace(monkeypatch)

    class Mapping(dict):
        pass

    project = Project()
    session = DocumentSession(project)
    project.presentation = {"version": 1, "views": {"v": Mapping(a=1)}}
    store_workspace(session, {"a": (1, 2)})
    assert used == []
    assert project.presentation["workspace"] == {"a": [1, 2]}
    assert project.presentation["views"] == {"v": {"a": 1}}


def test_read_only_and_open_transaction_never_reach_optimized_route(monkeypatch):
    used = spy_replace(monkeypatch)
    session = DocumentSession(Project())
    session.read_only = True
    with pytest.raises(PermissionError):
        store_workspace(session, {"a": 1})
    session.read_only = False
    with session.transaction("outer", solver_affecting=False):
        store_workspace(session, {"a": 1})
    assert used == []


def test_patched_transaction_takes_general_route():
    session = DocumentSession(Project())
    used = []
    real = session.transaction

    def tx(*a, **k):
        used.append(1)
        return real(*a, **k)

    session.transaction = tx
    store_workspace(session, {"a": 1})
    assert used and session.project.presentation["workspace"] == {"a": 1}
