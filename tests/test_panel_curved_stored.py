"""The same cylinder stored in another way: the stresses of its panels stay.  A file of its own, because the 8-node models take time."""
import math
from functools import cache

import numpy as np
import pytest
from anyfem.model.attributes import LoadCase

pytest.importorskip("anybuckling.panels")
from test_panel_curved import F, P, TURN, Leg  # noqa: E402

TILTED = np.linalg.qr(np.array([[1., .3, -.5], [.2, 1., .4], [.6, -.1, 1.]]))[0]
TILTED = TILTED * np.linalg.det(TILTED)


VARIANTS = {"stored from the top": dict(down=True), "begins elsewhere": dict(seam=-200.), "over the seam of the angle": dict(turn="half a panel"),
            "tilted": dict(turn="tilted"), "tilted, stored from the top": dict(turn="tilted", down=True)}


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("name", VARIANTS)
def test_it_does_not_matter_how_the_cylinder_is_stored(order, name):
    """Fixed at the lower end, and with pressure on some plates only, so that every stress is there and varies."""
    half = math.pi / TURN
    turns = {"half a panel": np.array([[math.cos(half), -math.sin(half), 0.], [math.sin(half), math.cos(half), 0.], [0., 0., 1.]]), "tilted": TILTED}
    options = dict(VARIANTS[name])
    options["turn"] = turns.get(options.get("turn"))
    one, other = as_it_is(order), uneven(Leg(order=order, flush=True, **options))
    assert other == pytest.approx(one, abs=1e-9 * np.abs(one).max())


def uneven(leg):
    some = {0, 1, 5}
    loads = leg.solve(LoadCase("some", pressures=leg.outside(P, some), line_loads=leg.squeeze(F)[:7]))
    assert not any(loads.reasons) and not loads.case_reasons
    found = leg.over_places(loads)
    assert np.abs(found).max() > 20
    return found


@cache
def as_it_is(order):
    return uneven(Leg(order=order, flush=True))
