"""The tripod leg section: a cylinder of plates with beam stiffeners and beam ring girders, all pointing to the axis."""
import math
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from anyfem.application.leg_example import LEG_DIMENSIONS, LEG_NAME, LegDimensions, leg_description, tripod_leg_section
from anyfem.io.project_file import project_from_dict, project_to_dict

SMALL = LegDimensions(bays=2, stiffeners_per_turn=8, target_size=1.)


@pytest.fixture(scope="module")
def leg():
    return tripod_leg_section()


def _inward(project, edge):
    middle = project.geometry.sample_edge(edge, np.array([.5]))[0]
    return -np.array([middle[0], middle[1], 0.]) / math.hypot(middle[0], middle[1])


def test_dimensions_groups_loads_and_supports(leg):
    g, d = leg.geometry, LEG_DIMENSIONS
    assert leg.name == LEG_NAME and not g.validate_topology()
    assert len(g.faces) == len(leg.face_sections) == 5 * 48
    assert set(leg.face_sections.values()) == {"Skin 22 mm"}
    assert {name: len(items) for name, items in g.groups.items()} == {
        "Skin": 240, "Longitudinal stiffeners": 5 * 48, "Ring girders": 6 * 48}
    assert Counter(name.split(" at ")[0] for name in leg.edge_sections.values()) == {
        "Stiffener FB 300×14": 240, "Ring girder T600×14/200×20": 288}
    points = np.array([g.vertex_position(v) for v in g.vertices])
    np.testing.assert_allclose(np.hypot(points[:, 0], points[:, 1]), 6., rtol=1e-14)
    assert sorted(set(points[:, 2])) == [-16., -12., -8., -4., 0., 4.]
    assert len(g.members) == 48 + 6
    assert Counter(edge for m in g.members for edge in {use.edge_id for use in g.member_edge_uses.values() if use.member_id == m}) == {
        edge: 1 for edge in leg.edge_sections}
    assert len(leg.supports) == 48 and len(leg.wet_surfaces) == 4 * 48           # the bay above z = 0 is dry
    case = leg.load_case("default")
    assert len(case.line_loads) == 48 and len(case.wet_pressures) == 1
    assert -case.line_loads[0].force_per_length[2] * math.tau * d.radius == pytest.approx(100.e6)


def test_every_beam_points_to_the_axis_and_stands_on_the_skin(leg):
    for edge, name in leg.edge_sections.items():
        inward, web = _inward(leg, edge), leg.beam_section_frame(edge)[2]
        assert float(web @ inward) == pytest.approx(1., abs=1e-12), name
        section = leg.beam_section_of(edge)
        offset = np.asarray(leg.beam_offset_vector(edge))
        np.testing.assert_allclose(offset, (section.centroid_from_attachment()[1] + .011) * inward, atol=1e-9)


def test_every_panel_is_found_between_stiffeners_and_ring_girders():
    from anyfem.presentation.intersections import geometry_intersections

    panels = geometry_intersections(tripod_leg_section(LegDimensions(bays=1))).panels.panels
    assert len(panels) == 48
    for panel in panels:
        assert (panel.shape, panel.refused, panel.unclear, panel.thickness) == ("curved plate", ("a curved plate",), (), .022)
        assert sorted((side.roles, side.straight) for side in panel.sides) == [
            (("girder",), False), (("girder",), False), (("stiffener",), True), (("stiffener",), True)]
        assert sorted(side.length for side in panel.sides) == pytest.approx([math.tau * 6. / 48] * 2 + [4., 4.], abs=1e-5)


def _solved(dimensions):
    """Mean displacement of the skin along the axis and outwards, by height."""
    from anyfem.solve.run import solve_linear_static

    project = tripod_leg_section(dimensions)
    mesh = project.generate_mesh()
    assert mesh.quads and mesh.beams and not mesh.tris
    moved = solve_linear_static(project, mesh=mesh).displacements.reshape(-1, 6)
    where = np.array([mesh.nodes[node] for node in mesh.nodes], dtype=float)
    radius = np.hypot(where[:, 0], where[:, 1])
    skin = np.abs(radius - dimensions.radius) < 1e-6
    outward = (moved[:, 0] * where[:, 0] + moved[:, 1] * where[:, 1]) / radius
    return lambda z: tuple(float(value[skin & (np.abs(where[:, 2] - z) < 1e-6)].mean()) for value in (moved[:, 2], outward))


def test_compression_shortens_a_dry_leg_as_its_steel_area_says():
    d = replace(SMALL, bays=3, base_z=0.)
    assert not tripod_leg_section(d).wet_surfaces
    at = _solved(d)
    area = math.tau * d.radius * d.skin_thickness + d.stiffeners_per_turn * math.prod(d.stiffener)
    shortening = at(4.)[0] - at(8.)[0]                # of the bay in the middle, away from the ends
    assert shortening == pytest.approx(d.axial_force * d.ring_spacing / (210.e9 * area), rel=.015)


def test_water_presses_the_skin_inwards_and_more_at_the_bottom():
    at = _solved(replace(SMALL, axial_force=1.))
    low, high = at(-14.)[1], at(-10.)[1]
    assert low < high < 0.


def test_save_and_open_keep_the_leg(leg):
    again = project_from_dict(project_to_dict(leg))
    assert again.edge_sections == leg.edge_sections and again.face_sections == leg.face_sections
    for edge in list(leg.edge_sections)[::37]:
        assert again.beam_offset_vector(edge) == leg.beam_offset_vector(edge)


def test_description_states_the_main_dimensions():
    text = leg_description()
    for part in ("12 m diameter", "20 m length", "48 longitudinal stiffeners (FB 300×14) at 7.5°", "6 ring girders (T600×14/200×20) at 4 m",
                 "100 MN", "not a design load case"):
        assert part in text


@pytest.mark.parametrize("change", [
    {"stiffeners_per_turn": 10}, {"stiffeners_per_turn": 4}, {"bays": 0}, {"bays": 1.5}, {"ring_spacing": 0.}, {"stiffener": (6., .014)},
    {"ring_girder": (5.99, .014, .2, .02)}, {"skin_thickness": -.01}, {"radius": math.nan}])
def test_dimensions_that_give_no_leg_are_refused(change):
    with pytest.raises(ValueError):
        tripod_leg_section(replace(SMALL, **change))
