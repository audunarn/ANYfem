"""A measurement as a line of text, shared by both windows."""
from __future__ import annotations

import numpy as np

#: The unit dimension and power behind each unit ANYgeometry gives.
_DIMENSIONS = {"m": ("length", 1), "m^2": ("length", 2), "rad": ("angle", 1)}


def measurement_text(result, units=None) -> tuple[str, str]:
    """``(line, note)``: the value with its unit, and why it is only approximate.

    ``units`` is the project's display profile; without one the value is given
    as ANYgeometry gives it (metres, radians). ``note`` is empty unless the
    measurement says it is approximate. An accuracy of None is "not stated" and
    is shown without a mark, which does not say that it is exact.
    """
    values = np.atleast_1d(np.asarray(result.value, dtype=float))
    unit = "" if result.unit == "1" else result.unit
    if units is not None and result.unit in _DIMENSIONS:
        dimension, power = _DIMENSIONS[result.unit]
        values = values * units.factor(dimension, result.unit if dimension == "angle" else "m") ** power
        values = values / units.factor(dimension) ** power
        unit = units.symbol(dimension) + ("" if power == 1 else f"^{power}")
    rendered = ", ".join(f"{value:.7g}" for value in values)
    if isinstance(result.value, tuple):
        rendered = f"({rendered})"
    if result.kind == "angle" and units is None:
        rendered += f" ({np.rad2deg(values[0]):.7g} deg)"
    if unit:
        rendered += f" {unit}"
    # Read with a default: an older ANYgeometry has neither of the two.
    if getattr(result, "accuracy", None) != "approximate":
        return f"{result.kind}: {rendered}", ""
    return f"{result.kind}: about {rendered} (approximate)", getattr(result, "note", "")


__all__ = ["measurement_text"]
