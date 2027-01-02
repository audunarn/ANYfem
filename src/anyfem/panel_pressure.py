"""How the pressure varies over a panel, from the loads themselves.

The solver gets one pressure for each element, that at its middle.  With one row of elements between two stiffeners these
numbers do not show how the pressure changes from one stiffener to the next.  The solver build notes where a load case's
pressures come from (:func:`note_plate_pressure`, :func:`note_wet_pressures`), and :func:`pressure_over` evaluates them again
at many points of each element.  What it finds in the middle of an element must be what the solver got; pressures that are
known for each element only (a mapping by element, a mapped history) get :data:`PER_ELEMENT`, and their change over a panel is
estimated from the elements beside it (:func:`anyfem.panel_buckling._estimated_pressure`).

A peak of a pressure field that is narrower than an eighth of an element can pass between the points.  The solver, which takes
one value for each element, does not see such a peak either.
"""
from __future__ import annotations

import weakref
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

__all__ = ["CHANGED", "NOT_NOTED", "PER_ELEMENT", "TRIANGLES", "note_plate_pressure", "note_wet_pressures", "pressure_over", "sources"]

TRIANGLES = ("one row of elements with triangles, and a pressure that is known for each element only: that does not show how high it is at the "
             "corners of the panel. Give the pressure as an equation, or use a finer mesh here")
PER_ELEMENT = ("one row of elements, a pressure that is known for each element only, and no plate beside it in the same plane that shows how "
               "the pressure varies: at least two rows each way are needed")
CHANGED = "one row of elements and a pressure on them that is not what its loads give: solve again"
NOT_COMPLETE = "the notes on where its pressures come from are not complete, or are of another load case: solve again"
NOT_NOTED = "one row of elements and a load case that does not say where its pressure comes from: solve again"
SAME = 1e-9                                 # relative difference between two evaluations of one pressure
FORCES = "a wet pressure that reaches the model as forces on the nodes, so that its pressure on the panel is not known here"
NOTHING = 1e-6                              # Pa, left by rounding where parts cancel
POINTS = np.linspace(0., 1., 9)             # places in each direction of an element


@dataclass(frozen=True)
class _Plate:
    """The same pressure on every one of these elements."""
    elements: frozenset
    value: float


@dataclass(frozen=True)
class _Surface:
    """What the pressure needs of a wet surface, as it was when the case was built."""
    targets: tuple                          # the plates or elements it was on
    fluid_side: str
    interior_point: tuple | None
    name: str
    id: str


@dataclass(frozen=True)
class _Wet:
    """A pressure field on wet surfaces, or a pressure for each plate; the project can be edited afterwards."""
    surfaces: tuple                         # of _Surface
    context: object
    field: object                           # None with by_face
    by_face: dict | None                    # face -> Pa
    factor: float


@dataclass(frozen=True)
class _Each:
    """A wet pressure that is known for each element of its surfaces only."""
    surfaces: tuple                         # of _Surface
    elements: frozenset | None              # those with a pressure, where that is known


@dataclass(frozen=True)
class _Forces:
    """A pressure that the solver gets as forces on the nodes: no element shows it."""
    surfaces: tuple                         # of _Surface


@dataclass(frozen=True)
class _Seal:
    """Of all pressures on the elements, when the case was complete."""
    value: str


@dataclass(frozen=True)
class _Lost:
    """Wet pressures that could not be noted, on these surfaces or on any.  It is not known what they are: they can also be forces on the
    nodes, which no element shows, so :func:`lost_on` refuses the panels, whatever their mesh is."""
    reason: str
    surfaces: tuple | None = None
    beside: bool = True                     # whether it can be known for each element only: then it also counts for panels beside it
    elements: tuple | None = None           # instead of surfaces
    forces: bool = False                    # whether it is forces on the nodes, so no part of the pressure on any element


# The notes are not put on the solver's load case, because it assembles the loads of an untouched load case only by its fast route.
# They are kept beside it, by identity, as long as it lives; a copy of it has none.  They keep plain values of the project, not its records:
# those can be edited or replaced, and must not change a result or refuse panels that they do not touch.
_SOURCES: dict = {}


def _noted(target) -> list:
    key = id(target)
    if key not in _SOURCES:
        _SOURCES[key] = weakref.ref(target, lambda _gone: _SOURCES.pop(key, None)), []
    return _SOURCES[key][1]


def sources(case) -> tuple:
    """Where the pressures of a solver load case come from, as noted when it was built."""
    kept, noted = _SOURCES.get(id(case), (None, ()))
    return tuple(noted) if kept is not None and kept() is case else ()


def _why(error) -> str:
    return f"a pressure that cannot be evaluated again: {str(error) or type(error).__name__}"            # a MemoryError has no text


def notes_to_send(case) -> tuple:
    """The notes of a case for another process, as ``(a mark of the case and all its notes, notes)``, or nothing without a note.

    Each note is ``(bytes, its surfaces, whether it counts for panels beside it, its elements, whether it is forces on the nodes)``: one that
    cannot be sent or read there never stops the result, and only the panels that it can concern are refused.
    """
    from .job_process import dumps
    made = []
    for source in sources(case):
        if isinstance(source, _Lost):
            where = source.surfaces, source.beside, source.elements, source.forces
        else:
            elements = tuple(sorted(map(int, source.elements))) if isinstance(source, _Plate) else None
            where = getattr(source, "surfaces", None), not isinstance(source, (_Plate, _Wet, _Forces)), elements, isinstance(source, _Forces)
        try:
            made.append((dumps(source), *where))
        except Exception as error:          # as in note_wet_pressures: any record that ANYfem can solve with
            made.append((dumps(_Lost(_why(error), *where)), *where))
    return (_mark(case, made), tuple(made)) if made else ()


def _mark(case, notes) -> str:
    """Of these notes, in this order, and the case that they belong to."""
    mark = sha256(repr((case.name, len(notes))).encode() + _sealed(case).encode())
    for data, *where in notes:
        mark.update(sha256(data).digest() + sha256(repr(where).encode()).digest())
    return mark.hexdigest()


def notes_arrived(case, notes) -> None:
    """Put the notes back beside the case that came with them.  ``None``: there should have been an answer whether it has any."""
    from .job_process import loads
    if case is None or notes == ():
        return
    mark, notes = notes or ("", ())
    if mark != _mark(case, notes):
        _noted(case)[:] = [_Lost(NOT_COMPLETE)]
        return
    made = []
    for data, *where in notes:
        try:
            made.append(loads(data))
        except Exception as error:
            made.append(_Lost(_why(error), *where))
    _noted(case)[:] = made


def note_plate_pressure(target, elements, value) -> None:
    _noted(target).append(_Plate(frozenset(elements), float(value)))


def note_wet_pressures(project, case, factor, target, envelope, resolve=None) -> None:
    """``envelope(case, load)`` is what the load's envelope makes of it in the case, and ``resolve`` finds the plates or elements of a
    scope.  Never stops the build of the model."""
    try:
        made = _wet_notes(project, case, factor, envelope, resolve)
    except Exception as error:              # any record that ANYfem can solve with, also a class of its own
        made = [_Lost(_why(error))]
    if made:
        _noted(target).extend(made)


def _surface(project, item, resolve) -> _Surface:
    point = item.interior_point
    targets = resolve(project, item.region, item.ref, geometry_kinds=("face",), mesh_kinds=("element", "element_face"))
    return _Surface(tuple(targets), str(item.fluid_side), None if point is None else tuple(float(value) for value in point), str(item.name), str(item.id))


def _for_each_element(history) -> bool:
    """Whether the solver gets one pressure for each element from it; the other kinds, and any that is not known here, are forces on the nodes."""
    from anyloads.pressure_history import MappedPressureHistory
    from anyloads.source_pressure_history import SourceAwarePressureHistory
    from anyloads.spectral_pressure_history import SpectralMappedPressureHistory
    return type(history) in (MappedPressureHistory, SourceAwarePressureHistory, SpectralMappedPressureHistory)


def forces_on(mesh, case) -> set:
    """The elements under a pressure that the solver gets as forces on the nodes."""
    return {name for source in sources(case) if isinstance(source, _Forces) for name in _on_surfaces(mesh, source.surfaces)[0]}


def lost_on(mesh, case) -> tuple[dict, dict]:
    """``element -> reason`` where a pressure can be of which nothing is known, which concerns the panels on these elements with any mesh:
    it can be forces on the nodes.  The second is of those that can be known for each element only: they also concern a panel beside
    them where the change of the pressure comes from there."""
    found, beside = {}, {}
    for source in sources(case):
        if isinstance(source, _Lost):
            try:
                if source.elements is not None:
                    names = source.elements
                else:
                    names = (*mesh.quads, *mesh.tris) if source.surfaces is None else _on_surfaces(mesh, source.surfaces)[0]
            except ValueError:              # it is not known where
                names = (*mesh.quads, *mesh.tris)
            for name in names:
                found.setdefault(int(name), source.reason)
                if source.beside:
                    beside.setdefault(int(name), source.reason)
    return found, beside


def several_for_each_element(mesh, case, names) -> bool:
    """Whether more than one pressure is known for each element only, on these elements."""
    given = (_on_surfaces(mesh, source.surfaces)[0] if source.elements is None else source.elements for source in sources(case) if isinstance(source, _Each))
    return sum(any(name in elements for name in names) for elements in given) > 1


def _on_surfaces(mesh, surfaces) -> tuple[dict, dict]:
    """``element -> _Surface`` and ``plate -> elements``."""
    from anygeometry import EntityRef
    from .solve.build import _elements_on_target
    owner, by_face = {}, {}
    for surface in surfaces:
        for target in surface.targets:
            elements = _elements_on_target(mesh, target)
            owner.update(dict.fromkeys(map(int, elements), surface))
            if isinstance(target, EntityRef):
                by_face.setdefault(int(target.id), []).extend(elements)
    return owner, by_face


def known_for_each_element(mesh, case) -> set:
    """The elements where a part of the pressure is known for each element only."""
    return {name for source in sources(case) if isinstance(source, _Each)
            for name in (_on_surfaces(mesh, source.surfaces)[0] if source.elements is None else source.elements)}


def surfaces_for_each_element(mesh, case) -> set:
    """All elements of the surfaces of those parts, also the ones that are given as dry."""
    return {name for source in sources(case) if isinstance(source, _Each) for name in _on_surfaces(mesh, source.surfaces)[0]}


def note_complete(target) -> None:
    """The case has all its loads: from here on a change of a pressure that nothing else shows is noticed.  Never stops the build."""
    if any(isinstance(source, _Each) for source in sources(target)):
        try:
            _noted(target).append(_Seal(_seal(target.pressure_loads)))
        except (TypeError, ValueError):     # not one number for each element: the panels are refused
            pass


def _seal(pressures) -> str:
    """Of one number for each element; also those of zero count."""
    names = sorted(pressures)
    return sha256(np.array(names, dtype=np.int64).tobytes() + np.array([float(pressures[name]) for name in names]).tobytes()).hexdigest()


def _wet_notes(project, case, factor, envelope, resolve) -> list:
    if resolve is None:
        from .solve.build import _attribute_targets as resolve
    made = []
    for load in case.wet_pressures:
        size = float(factor) * envelope(case, load)
        if not size or not load.scale:                          # no pressure, wherever it would be
            continue
        if load.mapping is not None and not any(load.mapping.values()):
            continue
        surfaces = tuple(_surface(project, item, resolve) for item in project.wet_surfaces if not load.surfaces or item.id in load.surfaces)
        try:
            if load.history is not None and not _for_each_element(load.history):
                made.append(_Forces(surfaces))
                continue
            if load.history is not None or (load.mapping is not None and load.mapping_key != "face"):
                made.append(_Each(surfaces, None if load.mapping is None else frozenset(int(name) for name, value in load.mapping.items() if value)))
                continue
            by_face = None if load.mapping is None else {face: load.scale * value for face, value in load.mapping.items()}
            made.append(_Wet(surfaces, deepcopy(case.context()), deepcopy(load.field) if by_face is None else None, by_face, size))
        except Exception as error:          # as above, but known where it acts
            made.append(_Lost(_why(error), surfaces, load.history is not None or (load.mapping is not None and load.mapping_key != "face")))
    return made


def _places(corners, middles=None) -> np.ndarray:
    """Points of a quadrilateral or a triangle, its middle first.  ``middles``: the nodes in the middle of its sides, where these are curved."""
    one, two = (item.ravel() for item in np.meshgrid(POINTS, POINTS))
    if len(corners) == 3:
        kept = one + two <= 1 + 1e-12
        one, two = one[kept], two[kept]
        weights = np.column_stack([1 - one - two, one, two])
        bows = 4 * weights * np.roll(weights, -1, axis=1)
    else:
        weights = np.column_stack([(1 - one) * (1 - two), one * (1 - two), one * two, (1 - one) * two])
        bows = 4 * np.column_stack([one * (1 - one) * (1 - two), two * (1 - two) * one, one * (1 - one) * two, two * (1 - two) * (1 - one)])
    points = weights @ corners
    if middles is not None:
        points = points + bows @ (middles - (corners + np.roll(corners, -1, axis=0)) / 2)
    return np.vstack([np.mean(corners, axis=0), points])


def pressure_over(mesh, case, corners: dict, middle: bool = False, on: dict | None = None, middles: dict | None = None) -> dict:
    """``element -> (points, pressures, rest)`` along the element's normal in Pa, or a reason; the element's middle is the first point.

    The rest is the part of the pressure that is known for each element only, one number, and None without such a part.
    ``corners`` has the corners of each element that is asked for, ``case`` is the solver's load case; ``middle``: nowhere else.
    ``on``: for elements of a curved plate, what moves places between their corners onto the plate.  ``middles``: the places in the middle
    of their sides, for elements whose sides are curved also on the plate.
    """
    from anyloads import LoadError
    from .model.wetfield import fluid_sign
    from .solve.build import _element_centroid_normal
    names = sorted(corners)
    points = {name: np.mean(corners[name], axis=0)[None] if middle else _places(corners[name], (middles or {}).get(name)) for name in names}
    # The solver reads a pressure at the mean of the corners: that place stays the first, to compare with, and is left out at the end.
    on = {name: move for name, move in (on or {}).items() if name in points}
    points |= {name: np.vstack([points[name][:1], move(points[name])]) for name, move in on.items()}
    values = {name: np.zeros(len(points[name])) for name in names}
    size, reasons, each = dict.fromkeys(names, 0.), {}, set()            # of the parts, which can be opposite
    noted = sources(case)

    def field(source, wet):
        found = np.asarray(source.field.evaluate(source.context, np.vstack([points[name] for name in wet])), dtype=float)
        if not np.isfinite(found).all():
            raise ValueError("not a number")
        return dict(zip(wet, np.split(found, np.cumsum([len(points[name]) for name in wet])[:-1])))

    lost = next((source.reason for source in noted if isinstance(source, _Lost) and source.surfaces is None and source.elements is None), None)
    if lost:
        return dict.fromkeys(names, lost)
    complete = None
    for source in noted:
        if isinstance(source, (_Seal, _Forces)) or (isinstance(source, _Lost) and source.forces):          # of forces the panels are refused elsewhere
            continue
        if isinstance(source, _Plate):
            parts = {name: np.full(len(points[name]), source.value) for name in names if name in source.elements}
        else:
            try:
                if isinstance(source, (_Each, _Lost)) and source.elements is not None:
                    owner, by_face = source.elements, {}
                else:
                    owner, by_face = _on_surfaces(mesh, source.surfaces)
                wet = [name for name in names if name in owner]
                if not wet:
                    continue
                if isinstance(source, _Lost):
                    reasons.update(dict.fromkeys(wet, source.reason))
                    continue
                if isinstance(source, _Each):
                    each.update(wet)
                    if complete is None:
                        complete = _sealed(case) in [item.value for item in noted if isinstance(item, _Seal)]
                    if not complete:
                        reasons.update((name, CHANGED) for name in wet if name not in reasons)
                    continue
                if source.by_face is not None:
                    of = {element: value for face, value in source.by_face.items() for element in by_face.get(face, ())}
                    parts = {name: np.full(len(points[name]), of.get(name, 0.)) for name in wet}
                else:
                    try:
                        parts = field(source, wet)
                    except (LoadError, ValueError):         # which elements is it
                        parts = {}
                        for name in wet:
                            try:
                                parts.update(field(source, [name]))
                            except (LoadError, ValueError) as error:
                                reasons[name] = _why(error)
                for name, part in list(parts.items()):
                    if np.any(part):
                        try:
                            parts[name] = source.factor * fluid_sign(owner[name], *_element_centroid_normal(mesh, name)) * part
                        except (LoadError, ValueError) as error:
                            reasons[name] = _why(error)
            except (LoadError, ValueError) as error:        # also code that is not trusted any more
                return dict.fromkeys(names, _why(error))
        for name, part in parts.items():
            values[name] += part
            size[name] += float(np.abs(part).max())
    made = {}
    for name in names:
        given = case.pressure_loads.get(name, 0.)
        if name in reasons or (not noted and np.any(given)):
            made[name] = reasons.get(name, NOT_NOTED)
        elif name in each and np.ndim(given) == 0 and np.isfinite(given):
            rest = float(given) - values[name][0]
            made[name] = points[name], values[name], rest if abs(rest) > NOTHING else 0.
        elif np.ndim(given) or not abs(values[name][0] - float(given)) <= SAME * max(size[name], abs(float(given))):      # also NaN
            made[name] = CHANGED
        else:
            made[name] = points[name], values[name], None
    for name in on:
        if not isinstance(made[name], str):
            made[name] = made[name][0][1:], made[name][1][1:], made[name][2]
    return made


def _sealed(case) -> str:
    try:
        return _seal(case.pressure_loads)
    except (TypeError, ValueError):         # not one number for each element any more
        return "changed"
