"""Name the working face, location, source face and builder groups on a mesher face refusal.

ANYmesher records ``quad_first_face`` / ``quad_first_location`` on a per-face quad-first
refusal without changing its message (its own recovery stores ``str(error)`` in successful
fallback results).  This module renders them, with the source lineage and the geometry
groups, at ANYfem's outer meshing boundary only, after any recovery has run.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Mapping, TypeVar

from anygeometry import EntityRef, Plane
from anymesher.errors import MeshError

__all__ = ["closed_cut_refusal", "call_naming_source_faces", "call_parallel_naming_source_faces", "name_source_of_face_refusal"]

T = TypeVar("T")


_STAGE_PREFIX = "ANYfem mesh stage: "


def refusal_stage(error: BaseException) -> str | None:
    for note in getattr(error, "__notes__", ()):
        if isinstance(note, str) and note.startswith(_STAGE_PREFIX):
            return note.removeprefix(_STAGE_PREFIX)
    return None


def source_stage(stage, action, /, *args, **kwargs):
    """Retain the original owner exception, including its diagnostic and type."""
    from anygeometry import GeometryError
    from .structural_preparation import StructuralPreparationError

    try:
        return action(*args, **kwargs)
    except (GeometryError, MeshError, StructuralPreparationError) as error:
        error.add_note(_STAGE_PREFIX + stage)
        raise


def _source_faces(working: int, source_to_working: Mapping[str, Iterable[str]]) -> tuple[int, ...]:
    label = f"face:{int(working)}"
    return tuple(sorted(
        int(key.split(":", 1)[1]) for key, values in source_to_working.items()
        if key.startswith("face:") and label in tuple(values)))


def _groups(sources: tuple[int, ...], source_geometry: Any, source_revision: Any) -> tuple[str, ...] | None:
    """Groups holding any source face, read only at the revision the lineage came from (else ``None``)."""
    if source_geometry is None or not sources:
        return ()
    def current() -> bool:
        return source_revision is None or int(getattr(source_geometry, "revision", -1)) == int(source_revision)

    if not current():
        return None
    refs = {EntityRef("face", item) for item in sources}
    members = source_geometry.groups  # refusal path only: one membership view per refusal
    names = tuple(sorted(name for name, items in members.items() if refs.intersection(items)))
    # A committed edit between the check and the read would mix revisions: check again.
    return names if current() else None


def closed_cut_refusal(working: Any, source_to_working: Mapping[str, Iterable[str]], source_geometry: Any,
                       source_revision: Any = None, *, requested: Iterable[int] | None = None) -> str | None:
    """What to say if a flat plate goes through the middle of a curved free-form plate, which cannot be meshed yet.

    The cut is then a closed curve: a hole in the curved face, whose edges the piece inside it and the flat plate also
    have. The mesher refuses such a model in the end, but after up to 39 minutes and without naming a plate. Meshing it
    is held by the owner, see ``docs/NURBS_CUT_MESH_RELEASE_HOLD.md``. ``requested``: the working faces to mesh, if not all;
    a cut that none of them has part in does not matter then.
    """
    from anygeometry.nurbs import NurbsSurface
    from anygeometry.support_curves import PlaneNurbsCurve

    cuts, requested = [], None if requested is None else set(requested)
    for identifier, face in sorted(working.faces.items()):
        if not isinstance(face.surface, NurbsSurface):
            continue
        for hole in face.holes:
            if not all(isinstance(working.edges[use.edge].curve, PlaneNurbsCurve) for use in hole):
                continue
            beside = set(working.faces_using_edge(hole[0].edge)) - {identifier}
            flat = {item for item in beside if isinstance(working.faces[item].surface, Plane)}
            inside = {item for item in beside - flat if working.faces[item].surface == face.surface}
            if flat and inside and (requested is None or requested & ({identifier} | flat | inside)):
                sources = [sorted({source for item in items for source in _source_faces(item, source_to_working)})
                           for items in (flat, (identifier,))]
                if sources not in cuts:
                    cuts.append(sources)
    if not cuts:
        return None

    def plates(numbers):
        return ("plates " if len(numbers) > 1 else "plate ") + ", ".join(map(str, numbers))

    groups = _groups(tuple(sorted({item for cut in cuts for items in cut for item in items})), source_geometry, source_revision)
    return ("; ".join(f"{plates(flat)} {'go' if len(flat) > 1 else 'goes'} through the curved {plates(curved)} away from its edges" for flat, curved in cuts)
            + ". A curved free-form plate with such a closed cut cannot be meshed yet, with any strategy. No mesh was made. "
              "Take the flat plate out, or let it end before the curved plate"
            + (f" [groups: {'; '.join(groups)}]" if groups else ""))


def _name_plates_in_text(error, source_to_working, source_geometry, source_revision) -> None:
    """Add the project's plates to a refusal that names working faces in its text, if their numbers differ there.

    The working model is numbered without gaps: after a deletion its face 2 can be plate 3, and plate 2 another one.
    """
    if not error.args or not isinstance(error.args[0], str):
        return
    original = error.__dict__.setdefault("refusal_message", error.args[0])
    if error.args[0] != original and not error.args[0].startswith(original + " [numbered for the mesh: "):
        original = error.__dict__["refusal_message"] = error.args[0]
    named = {number: _source_faces(number, source_to_working)
             for number in dict.fromkeys(map(int, re.findall(r"\bface (\d+)\b", original)))}
    if not any(sources and sources != (number,) for number, sources in named.items()):
        return
    sources = tuple(sorted({item for items in named.values() for item in items}))
    try:
        groups = _groups(sources, source_geometry, source_revision)
    except Exception:
        groups = None
    where = ", ".join(f"face {number} belongs to plate {', '.join(map(str, items))}" for number, items in named.items() if items)
    where = f"numbered for the mesh: {where} of the project"
    if groups:
        where += "; groups: " + "; ".join(groups)
    error.source_face_ids = sources
    error.builder_groups = groups
    error.args = (f"{original} [{where}]", *error.args[1:])


def name_source_of_face_refusal(error: BaseException, source_to_working: Mapping[str, Iterable[str]],
                                source_geometry: Any, source_revision: Any = None) -> None:
    """Render a mesher face refusal: ``[quad-first face W near (x, y, z); source face S; groups: ...]``.

    A :class:`MeshError` without ``quad_first_face`` is touched only if its text names a face whose
    number differs from that of its plate.  One that carries it keeps its type
    and cause and gains ``source_face_ids`` and ``builder_groups`` (``None`` when the
    source geometry changed since the lineage was prepared).  The suffix is rebuilt from
    the original message each time, so a re-raised refusal shows its current face.
    Diagnostics never replace the refusal.
    """
    if not isinstance(error, MeshError):
        return
    try:
        working = error.__dict__.get("quad_first_face")
        if working is None:
            _name_plates_in_text(error, source_to_working, source_geometry, source_revision)
            return
        if not error.args or not isinstance(error.args[0], str):
            return
        original = error.__dict__.setdefault("refusal_message", error.args[0])
        if error.args[0] != original and not error.args[0].startswith(original + " [quad-first face "):
            original = error.__dict__["refusal_message"] = error.args[0]
        sources = _source_faces(int(working), source_to_working)
        try:
            groups = _groups(sources, source_geometry, source_revision)
        except Exception:
            groups = None
        location = error.__dict__.get("quad_first_location")
        where = f"quad-first face {int(working)}"
        if location is not None:
            where += " near (%.4g, %.4g, %.4g)" % tuple(location)
        where += "; source face " + (", ".join(str(item) for item in sources) or "unknown")
        if groups:
            where += "; groups: " + "; ".join(groups)
        elif groups is None and sources:
            where += "; groups: unavailable (geometry changed)"
        error.source_face_ids = sources
        error.builder_groups = groups
        error.args = (f"{original} [{where}]", *error.args[1:])
    except Exception:  # diagnostics never replace the refusal
        return


def call_naming_source_faces(action: Callable[..., T], source_to_working: Mapping[str, Iterable[str]],
                             source_geometry: Any, source_revision: Any, *args: Any, **kwargs: Any) -> T:
    """Call ``action``; a mesher refusal naming a working face also names its source face(s).

    Exceptions raised by the caller's own cancellation callback (``cancellation_check``),
    or raised from one, propagate untouched; a typed cancellation signal is passed on
    unwrapped (owners type-check it, and it reports by return value).
    """
    raised: list[BaseException] = []
    check = kwargs.get("cancellation_check")
    if check is not None and callable(check):
        from anygeometry import is_cancellation_signal

        if not is_cancellation_signal(check):
            def tracked(*inner: Any, **named: Any) -> Any:
                try:
                    return check(*inner, **named)
                except BaseException as error:
                    raised.append(error)
                    raise

            kwargs["cancellation_check"] = tracked
    try:
        return action(*args, **kwargs)
    except MeshError as error:
        if not _raised_from(error, raised):
            if _from_worker(error):
                _tell_part_numbers(error)
            else:
                name_source_of_face_refusal(error, source_to_working, source_geometry, source_revision)
        raise


def call_parallel_naming_source_faces(run: Callable[..., T], source_to_working: Mapping[str, Iterable[str]],
                                      source_geometry: Any, source_revision: Any, working: Any,
                                      parameters: Mapping[str, Any], *args: Any, **kwargs: Any) -> T:
    """:func:`call_naming_source_faces` for the parallel route, which takes the mesher's options as one mapping."""
    def action(**check: Any) -> T:
        return run(working, {**parameters, **check}, *args, **kwargs)

    check = parameters.get("cancellation_check")
    return call_naming_source_faces(action, source_to_working, source_geometry, source_revision,
                                    **({} if check is None else {"cancellation_check": check}))


def _from_worker(error: BaseException) -> bool:
    """Whether the error was made in another process or thread: it then comes out of a future."""
    step = error.__traceback__
    while step is not None:
        if step.tb_frame.f_globals.get("__name__") == "concurrent.futures._base":
            return True
        step = step.tb_next
    return False


def _tell_part_numbers(error: BaseException) -> None:
    """A worker numbers its own part of the model from 1, and its error does not tell which part: name no plate."""
    if error.args and isinstance(error.args[0], str) and re.search(r"\bface \d+\b", error.args[0]):
        error.args = (f"{error.args[0]} [the number counts within one separate part of the model]", *error.args[1:])


def _raised_from(error: BaseException, raised: list[BaseException]) -> bool:
    """Whether ``error`` or an exception in its cause/context chain is one of ``raised`` (identity only)."""
    if not raised:
        return False
    seen: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and not any(current is item for item in seen):
        seen.append(current)
        if any(current is item for item in raised):
            return True
        following = current.__cause__
        current = current.__context__ if following is None else following
    return False
