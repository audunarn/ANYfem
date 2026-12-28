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
from copy import copy, deepcopy
from dataclasses import dataclass

import numpy as np

__all__ = ["CHANGED", "NOT_NOTED", "PER_ELEMENT", "note_plate_pressure", "note_wet_pressures", "pressure_over", "sources"]

PER_ELEMENT = ("one row of elements, a pressure that is known for each element only, and no plate beside it in the same plane that shows how "
               "the pressure varies: at least two rows each way are needed")
CHANGED = "one row of elements and a pressure on them that is not what its loads give: solve again"
NOT_NOTED = "one row of elements and a load case that does not say where its pressure comes from: solve again"
SAME = 1e-9                                 # relative difference between two evaluations of one pressure
POINTS = np.linspace(0., 1., 9)             # places in each direction of an element


@dataclass(frozen=True)
class _Plate:
    """The same pressure on every one of these elements."""
    elements: frozenset
    value: float


@dataclass(frozen=True)
class _Wet:
    """A pressure field on wet surfaces, or a pressure for each plate."""
    surfaces: tuple                         # copies, as they were when the case was built
    context: object
    load: object
    factor: float


@dataclass(frozen=True)
class _Each:
    """A wet pressure that is known for each element of its surfaces only; also one without pressure can have some at its sides."""
    surfaces: tuple                         # copies, as they were when the case was built


# The notes are not put on the solver's load case, because it assembles the loads of an untouched load case only by its fast route.
# They are kept beside it, by identity, as long as it lives; a copy of it has none.  They have copies of the wet surfaces and do not keep those
# alive: a surface that was replaced since must not refuse the panels that it does not touch.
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


def note_plate_pressure(target, elements, value) -> None:
    _noted(target).append(_Plate(frozenset(elements), float(value)))


def note_wet_pressures(project, case, factor, target, envelope) -> None:
    """``envelope(case, load)`` is what the load's envelope makes of it in the case."""
    for load in case.wet_pressures:
        surfaces = tuple(copy(item) for item in project.wet_surfaces if not load.surfaces or item.id in load.surfaces)
        size = float(factor) * envelope(case, load)
        if not size or not load.scale:                          # no pressure, wherever it would be
            continue
        if load.history is None and (load.mapping is None or load.mapping_key == "face"):
            _noted(target).append(_Wet(surfaces, deepcopy(case.context()), load, size))
        else:
            _noted(target).append(_Each(surfaces))


def _places(corners) -> np.ndarray:
    """Points of a quadrilateral or a triangle, its middle first."""
    one, two = (item.ravel() for item in np.meshgrid(POINTS, POINTS))
    if len(corners) == 3:
        kept = one + two <= 1 + 1e-12
        one, two = one[kept], two[kept]
        weights = np.column_stack([1 - one - two, one, two])
    else:
        weights = np.column_stack([(1 - one) * (1 - two), one * (1 - two), one * two, (1 - one) * two])
    return np.vstack([np.mean(corners, axis=0), weights @ corners])


def pressure_over(project, mesh, case, corners: dict) -> dict:
    """``element -> (points, pressures)`` along the element's normal in Pa, or a reason; the element's middle is the first point.

    ``corners`` has the corners of each element that is asked for, ``case`` is the solver's load case.
    """
    from anyloads import LoadError
    from .model.wetfield import fluid_sign
    from .solve.build import _element_centroid_normal, _wet_elements
    names = sorted(corners)
    points = {name: _places(corners[name]) for name in names}
    values = {name: np.zeros(len(points[name])) for name in names}
    size, reasons = dict.fromkeys(names, 0.), {}            # of the parts, which can be opposite
    noted = sources(case)

    def field(source, wet):
        found = np.asarray(source.load.field.evaluate(source.context, np.vstack([points[name] for name in wet])), dtype=float)
        if not np.isfinite(found).all():
            raise ValueError("not a number")
        return dict(zip(wet, np.split(found, np.cumsum([len(points[name]) for name in wet])[:-1])))

    for source in noted:
        if isinstance(source, _Plate):
            parts = {name: np.full(len(points[name]), source.value) for name in names if name in source.elements}
        else:
            try:
                owner, by_face = _wet_elements(project, mesh, source.surfaces)
                wet = [name for name in names if name in owner]
                if not wet:
                    continue
                if isinstance(source, _Each):
                    reasons.update(dict.fromkeys(wet, PER_ELEMENT))
                    continue
                if source.load.mapping is not None:
                    of = {element: source.load.scale * value for face, value in source.load.mapping.items() for element in by_face.get(face, ())}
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
                                reasons[name] = f"a pressure that cannot be evaluated again: {error}"
                for name, part in list(parts.items()):
                    if np.any(part):
                        try:
                            parts[name] = source.factor * fluid_sign(owner[name], *_element_centroid_normal(mesh, name)) * part
                        except (LoadError, ValueError) as error:
                            reasons[name] = f"a pressure that cannot be evaluated again: {error}"
            except (LoadError, ValueError) as error:        # also code that is not trusted any more, and a surface that is gone
                return dict.fromkeys(names, f"a pressure that cannot be evaluated again: {error}")
        for name, part in parts.items():
            values[name] += part
            size[name] += float(np.abs(part).max())
    made = {}
    for name in names:
        given = case.pressure_loads.get(name, 0.)
        if name in reasons or (not noted and np.any(given)):
            made[name] = reasons.get(name, NOT_NOTED)
        elif np.ndim(given) or not abs(values[name][0] - float(given)) <= SAME * max(size[name], abs(float(given))):      # also NaN
            made[name] = CHANGED
        else:
            made[name] = points[name], values[name]
    return made
