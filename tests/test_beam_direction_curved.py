"""The automatic web direction of a beam is the normal of its plate at the beam, also where the plate is curved."""
import math
import subprocess
import sys

import numpy as np
import pytest

from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.support_curves import PlaneNurbsCurve
from anygeometry.surfaces import Cone, CoonsSurface, Cylinder, Plane, RuledSurface
from anygeometry.operations import trim_face

from anyfem.model.materials import steel
from anyfem.model.project import Project, ProjectError
from anyfem.model.sections import BeamSection, PlateSection

R, HEIGHT = 6., 4.
ANGLES = (10., 45., 90., 133., 170.)


def _project(**section):
    project = Project(name="direction")
    project.add_material(steel("S355", .02))
    project.plate_sections["skin"] = PlateSection("skin", .02, "S355")
    project.beam_sections["bar"] = BeamSection("bar", "Flatbar", "S355", flange_width=.014, flange_thickness=.3, **section)
    return project


def _at(degrees, z=0., radius=R):
    return radius * math.cos(math.radians(degrees)), radius * math.sin(math.radians(degrees)), z


def _arc(g, start, end, first, last, z):
    return g.add_curve(start, end, EllipticArc((0., 0., z), (R, 0., 0.), (0., R, 0.), math.radians(first), math.radians(last - first)))


def _half_cylinder(**section):
    """Half a cylinder as one plate."""
    project = _project(**section)
    g = project.geometry
    a, b, c, d = (g.add_point(*_at(*corner)) for corner in ((0., 0.), (180., 0.), (180., HEIGHT), (0., HEIGHT)))
    edges = [_arc(g, a, b, 0., 180., 0.), g.add_line(b, c), _arc(g, d, c, 0., 180., HEIGHT), g.add_line(d, a)]
    face = g.add_face(edges, corners=(0, 1, 2, 3), surface=Cylinder(
        (0., 0., -1.), (0., 0., 1.), (1., 0., 0.), R, HEIGHT + 2., start_angle=-.1, sweep_angle=2 * math.pi))
    project.assign_plate(face, "skin")
    return project, face, edges


def _web(project, line):
    project.assign_beam(line, "bar")
    return project.beam_section_frame(line)[2]


def _sign(project, face):
    """1 when the normal of the plate points away from the axis."""
    normal, point = project.geometry.face_normal(face, .5, .5), project.geometry.face_point(face, .5, .5)
    return math.copysign(1., float(normal[:2] @ point[:2]))


@pytest.mark.parametrize("side", ["front", "back"])
def test_stiffeners_inside_a_curved_plate_point_to_the_axis(side):
    project, face, _edges = _half_cylinder(attachment_side=side)
    g, sign = project.geometry, 1. if side == "front" else -1.
    for angle in ANGLES:
        line = g.add_line(g.add_point(*_at(angle)), g.add_point(*_at(angle, HEIGHT)))
        np.testing.assert_allclose(_web(project, line), sign * _sign(project, face) * np.array(_at(angle, 0., 1.)), atol=1e-9)


def test_stiffeners_along_the_edges_of_a_curved_plate_point_to_the_axis():
    project, face, (_low, left, _high, right) = _half_cylinder()
    for line, angle in ((right, 0.), (left, 180.)):
        np.testing.assert_allclose(_web(project, line), _sign(project, face) * np.array(_at(angle, 0., 1.)), atol=1e-9)


@pytest.mark.parametrize("angle", ANGLES)
def test_a_curved_girder_inside_a_curved_plate_points_to_the_axis(angle):
    """The point in the middle between its ends is not on the plate; the middle of the line is."""
    project, face, _edges = _half_cylinder()
    g = project.geometry
    line = _arc(g, g.add_point(*_at(angle - 5., 2.)), g.add_point(*_at(angle + 5., 2.)), angle - 5., angle + 5., 2.)
    np.testing.assert_allclose(_web(project, line), _sign(project, face) * np.array(_at(angle, 0., 1.)), atol=1e-9)


def test_the_automatic_offset_goes_the_same_way():
    project, face, _edges = _half_cylinder(offset_mode="automatic")
    g = project.geometry
    line = g.add_line(g.add_point(*_at(40.)), g.add_point(*_at(40., HEIGHT)))
    web = _web(project, line)
    np.testing.assert_allclose(web, _sign(project, face) * np.array(_at(40., 0., 1.)), atol=1e-9)
    np.testing.assert_allclose(project.beam_offset_vector(line), .15 * web, atol=1e-9)


def test_stiffeners_on_a_cone_stand_at_right_angles_to_it():
    project = _project()
    g = project.geometry
    low, high, start, sweep = 6., 4., .2, 2.

    def ends(angle):
        return [(r * math.cos(angle), r * math.sin(angle), z) for r, z in ((low, 0.), (high, HEIGHT))]

    a, d = (g.add_point(*p) for p in ends(start))
    b, c = (g.add_point(*p) for p in ends(start + sweep))
    edges = [g.add_curve(p, q, EllipticArc((0., 0., z), (r, 0., 0.), (0., r, 0.), start, sweep))
             for p, q, r, z in ((a, b, low, 0.), (d, c, high, HEIGHT))]
    face = g.add_face([edges[0], g.add_line(b, c), edges[1], g.add_line(d, a)], corners=(0, 1, 2, 3), surface=Cone(
        (0., 0., 0.), (0., 0., 1.), (1., 0., 0.), low, high, HEIGHT, start_angle=start, sweep_angle=sweep))
    project.assign_plate(face, "skin")
    sign = _sign(project, face)
    for angle in (.5, 1.2, 2.):
        line = g.add_line(*(g.add_point(*p) for p in ends(angle)))
        normal = np.array([HEIGHT * math.cos(angle), HEIGHT * math.sin(angle), low - high]) / math.hypot(HEIGHT, low - high)
        # In the middle of the surface the old answer was right and is kept: it is a numerical derivative, good to about 1e-6.
        middle = angle == start + .5 * sweep
        np.testing.assert_allclose(_web(project, line), sign * normal, atol=2e-6 if middle else 1e-9)
        if middle:
            np.testing.assert_allclose(_web(project, line), g.face_normal(face, .5, .5), atol=1e-15)


def test_a_curved_bar_on_a_flat_plate_finds_its_plate_beside_an_opening():
    """The middle between the ends of the bar lies in the opening, which is no plate."""
    project = _project()
    g = project.geometry
    one, two = np.array([.8, 0., .6]), np.array([0., 1., 0.])           # leaning, so that no global direction is its normal

    def on(points):
        return g.add_points([x * one + y * two for x, y in points])

    outer = g.add_polyline(on([(-2., -2.), (2., -2.), (2., 2.), (-2., 2.)]), close=True)
    inner = g.add_polyline(on([(-.9, -.6), (-.9, .6), (.9, .6), (.9, -.6)]), close=True)
    face = g.add_face(outer, surface=Plane(-2. * one - 2. * two, 4. * one, 4. * two))
    trim_face(g, face, [[OrientedEdge(edge, True) for edge in inner]])
    start, end = on([(1.2, 0.), (-1.2, 0.)])
    line = g.add_curve(start, end, EllipticArc((0., 0., 0.), tuple(1.2 * one), tuple(1.2 * two), 0., math.pi))
    np.testing.assert_allclose(_web(project, line), g.face_normal(face, .5, .5), atol=1e-12)


@pytest.mark.parametrize("far", [0., 10000.])
@pytest.mark.parametrize("kind", ["plane", "coons", "ruled", "nurbs"])
def test_a_flat_plate_gives_the_same_direction_to_the_last_bit(kind, far):
    project = _project()
    g = project.geometry
    points = np.array([(0., 0., 0.), (3., .1, .7), (3.3, 2.9, 1.1)]) + far * np.array([1., 2., 3.])
    points = np.vstack([points, points[0] + points[2] - points[1]])
    if kind == "nurbs":
        surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.),
                               ((tuple(points[0]), tuple(points[3])), (tuple(points[1]), tuple(points[2]))))
        chart = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
        curves = [CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), (chart[i], chart[(i + 1) % 4]))) for i in range(4)]
        corners = [g.add_point(*curve.exact_point(0)) for curve in curves]
        edges = [g.add_curve(corners[i], corners[(i + 1) % 4], curve) for i, curve in enumerate(curves)]
        face = g.add_face(edges, surface=surface)
    else:
        edges = g.add_polyline(g.add_points(points), close=True)
        face = g.add_face(edges, **{"plane": lambda: {"surface": Plane(points[0], points[1] - points[0], points[3] - points[0])},
                                    "coons": dict, "ruled": lambda: {"surface": RuledSurface(
                                        points[:2], points[[3, 2]])}}[kind]())
    normal = g.face_normal(face, .5, .5)
    line = g.add_line(g.add_point(*(.8 * points[0] + .2 * points[1])), g.add_point(*(.8 * points[3] + .2 * points[2])))
    for edge in edges if kind == "nurbs" else (*edges, line):           # a line inside a NURBS plate has never found it
        p, q = g.sample_edge(edge, np.array([0., 1.]))
        axis = (q - p) / float(np.linalg.norm(q - p))
        expected = normal - float(normal @ axis) * axis
        assert np.array_equal(_web(project, edge), expected / float(np.linalg.norm(expected)))


@pytest.mark.parametrize("bow, twist", ((0., 0.), (0., .001), (0., .1), (.1, 0.), (.5, 0.)))
@pytest.mark.parametrize("corner", ((1., 1.), (.8, 1.3), (1.4, .7), (4., 4.)))
def test_beams_stay_on_one_side_of_a_plate_with_a_curved_edge_or_an_inward_corner(corner, bow, twist):
    """The local coordinates of such a plate can fold near the corner, and its normal there turns over although the plate does not."""
    project = _project(offset_mode="automatic")
    g = project.geometry
    a, b, c, d = (g.add_point(*at) for at in ((0., 0., 0.), (4., 0., 0.), (*corner, twist), (0., 4., 0.)))
    edges = [g.add_arc(a, g.add_point(2., -.2, bow), b), g.add_line(b, c), g.add_line(c, d), g.add_line(d, a)]
    face = g.add_face(edges)
    project.assign_plate(face, "skin")
    middle = g.face_normal(face, .5, .5)
    for edge in edges:
        assert float(_web(project, edge) @ middle) > .5
        assert float(np.array(project.beam_offset_vector(edge)) @ middle) > .08


def test_an_older_anygeometry_is_told_where_the_direction_is_needed(monkeypatch):
    """A 0.4.7 without ``anygeometry.oriented_normals`` still satisfies the base requirement: everything else works with it."""
    code = ("import sys; sys.modules['anygeometry.oriented_normals'] = None\n"
            "import anyfem.model, anyfem.application.mesh_publication, anyfem.application.examples")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120).stderr == ""
    from types import SimpleNamespace
    from anyfem.application.mesh_publication import _model_hash, beam_offsets_changed
    out_of_date = lambda: beam_offsets_changed(
        project, SimpleNamespace(kind="generated", source_model_hash=_model_hash(project), summary={}))
    monkeypatch.setitem(sys.modules, "anygeometry.oriented_normals", None)
    for given in (None, (0., 0., 1.)):
        project = _project(offset_mode="automatic", web_direction=given)
        g = project.geometry
        alone = g.add_line(g.add_point(0., 9., 0.), g.add_point(4., 9., 0.))
        project.assign_beam(alone, "bar")
        assert not out_of_date()
        edge, *rest = g.add_polyline(g.add_points(((0., 0., 0.), (4., 0., 0.), (4., 4., 0.), (0., 4., 0.))), close=True)
        project.assign_plate(g.add_face([edge, *rest]), "skin")
        assert not out_of_date()                                            # the only beam is not on the plate
        if given:
            assert np.array_equal(_web(project, edge), given)
        else:
            with pytest.raises(ProjectError, match="newer ANYgeometry"):
                _web(project, edge)
        assert out_of_date() is (given is None)                             # the direction from the plate is not known


def test_the_edge_of_a_nurbs_plate_cut_by_a_plane_gives_the_direction_there():
    """The edge is defined by the plane and the surface, and knows its place on the surface."""
    w = math.cos(math.pi / 4)
    bottom, deck = ((0., 6., 0.), (5.4, 6., 0.), (5.4, 0., 0.)), ((0., 7.5, 4.), (6., 7.5, 4.), (6., 0., 4.))
    surface = NurbsSurface(2, 1, (0., 0., 0., 1., 1., 1.), (0., 0., 1., 1.), tuple(zip(bottom, deck)), ((1., 1.), (w, w), (1., 1.)))
    cut = PlaneNurbsCurve.from_plane(Plane((0., 0., 3.), (1., 0., 0.), (0., 1., 0.)), surface, 0)
    cut = cut if round(float(cut.chart(0.)[0])) == 1 else cut.subcurve(1., 0.)
    project = _project()
    g = project.geometry
    chart = ((0., 0.), (1., 0.), (1., .75), (0., .75))
    corners = [g.add_point(*map(float, surface.exact_point(*at))) for at in chart]
    curves = [cut if i == 2 else CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), (chart[i], chart[(i + 1) % 4]))) for i in range(4)]
    edges = [g.add_curve(corners[i], corners[(i + 1) % 4], curve) for i, curve in enumerate(curves)]
    face = g.add_face(edges, surface=surface)
    normal = g.face_normal_many(face, [cut.chart(.5)])[0]
    start, end = g.sample_edge(edges[2], np.array([0., 1.]))
    axis = (end - start) / float(np.linalg.norm(end - start))
    across = normal - float(normal @ axis) * axis
    np.testing.assert_allclose(_web(project, edges[2]), across / float(np.linalg.norm(across)), atol=1e-9)


@pytest.mark.parametrize("y", [0., .8, 1.])
def test_a_curved_bar_stands_on_the_plate_it_lies_in_and_not_on_one_that_only_crosses_it(y):
    """The first plate crosses between the ends of the bar, across the bar, or touches the middle of the bar."""
    project = _project()
    g = project.geometry
    crossing = [(-2., y, -2.), (2., y, -2.), (2., y, 2.), (-2., y, 2.)]              # the first plate, so it wins where both do
    under = [(-2., -2., 0.), (2., -2., 0.), (2., 2., 0.), (-2., 2., 0.)]
    faces = [g.add_face(g.add_polyline(g.add_points(points), close=True), surface=Plane(
        points[0], tuple(np.subtract(points[1], points[0])), tuple(np.subtract(points[3], points[0])))) for points in (crossing, under)]
    line = g.add_curve(g.add_point(1., 0., 0.), g.add_point(-1., 0., 0.),
                       EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., math.pi))
    project.assign_beam(line, "bar")
    np.testing.assert_allclose(_web(project, line), g.face_normal(faces[1], .5, .5), atol=1e-12)


@pytest.mark.parametrize("y, on_plate", [(0., True), (1., False)])
def test_a_curved_bar_that_lies_on_no_plate_is_as_before(y, on_plate):
    """An arch over a plate takes the plate between its ends; a plate that touches its top is none of its own."""
    project = _project(attachment_side="front")
    g = project.geometry
    lean = np.array([0., .6, .8])
    across = np.cross((1., 0., 0.), lean)
    points = [y * lean + 2. * (i * np.array([1., 0., 0.]) + j * across) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    face = g.add_face(g.add_polyline(g.add_points(points), close=True), surface=Plane(points[0], points[1] - points[0], points[3] - points[0]))
    line = g.add_curve(g.add_point(1., 0., 0.), g.add_point(-1., 0., 0.),
                       EllipticArc((0., 0., 0.), (1., 0., 0.), tuple(lean), 0., math.pi))
    project.assign_beam(line, "bar")
    np.testing.assert_allclose(_web(project, line), g.face_normal(face, .5, .5) if on_plate else (0., 1., 0.), atol=1e-12)


def _flat(g, points):
    points = [np.asarray(point, dtype=float) for point in points]
    return g.add_face(g.add_polyline(g.add_points(points), close=True),
                      surface=Plane(points[0], points[1] - points[0], points[3] - points[0]))


@pytest.mark.parametrize("cuts", [(-2., -.2, .2, 2.), (-2., 0., 2.), (-2., -.02, .02, 2.), (-2., -.01, .01, 2.), (-2., -.003, .003, 2.)])
def test_a_curved_bar_over_joints_between_plates_finds_the_plate_at_its_middle(cuts):
    project = _project()
    g = project.geometry
    _flat(g, [(-2., 0., -2.), (2., 0., -2.), (2., 0., 2.), (-2., 0., 2.)])          # through the middle between the ends
    for low, high in zip(cuts, cuts[1:]):
        y = .85 if low < 0. < high else -.1                                          # not under the middle between the ends
        _flat(g, [(low, y, 0.), (high, y, 0.), (high, 2., 0.), (low, 2., 0.)])
    line = g.add_curve(g.add_point(1., 0., 0.), g.add_point(-1., 0., 0.),
                       EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., math.pi))
    project.assign_beam(line, "bar")
    np.testing.assert_allclose(np.abs(_web(project, line)), (0., 0., 1.), atol=1e-12)


@pytest.mark.parametrize("half", [.25, 2., 30.])
@pytest.mark.parametrize("touching_first", [True, False])
def test_a_short_curved_bar_takes_the_plate_it_lies_in_and_not_one_that_touches_it(half, touching_first):
    """Half a degree of arc is 52 mm long and leaves the plate that touches it by 0.06 mm only."""
    project = _project()
    g = project.geometry
    plates = [[(-7., R, -2.), (7., R, -2.), (7., R, 2.), (-7., R, 2.)], [(-7., -7., 0.), (7., -7., 0.), (7., 7., 0.), (-7., 7., 0.)]]
    for points in plates if touching_first else plates[::-1]:
        _flat(g, points)
    line = _arc(g, g.add_point(*_at(90. - half)), g.add_point(*_at(90. + half)), 90. - half, 90. + half, 0.)
    project.assign_beam(line, "bar")
    np.testing.assert_allclose(np.abs(_web(project, line)), (0., 0., 1.), atol=1e-12)


def test_a_slightly_curved_bar_keeps_its_narrow_plate_beside_one_that_touches_it():
    """10 m long, radius 1000 m: both plates hold only a short part of the bar."""
    project = _project()
    g = project.geometry
    _flat(g, [(-7., 0., -2.), (7., 0., -2.), (7., 0., 2.), (-7., 0., 2.)])
    _flat(g, [(-.015, -.02, 0.), (.015, -.02, 0.), (.015, .005, 0.), (-.015, .005, 0.)])
    radius, half = 1000., math.asin(5. / 1000.)
    start, end = (g.add_point(radius * math.cos(a), radius * math.sin(a) - radius, 0.) for a in (.5 * math.pi - half, .5 * math.pi + half))
    line = g.add_curve(start, end, EllipticArc((0., -radius, 0.), (radius, 0., 0.), (0., radius, 0.), .5 * math.pi - half, 2. * half))
    project.assign_beam(line, "bar")
    np.testing.assert_allclose(np.abs(_web(project, line)), (0., 0., 1.), atol=1e-12)


def test_a_curved_bar_on_a_deck_keeps_the_deck_where_a_shell_follows_it_too():
    project = _project()
    g = project.geometry
    a, b, c, d = (g.add_point(*_at(angle, z)) for angle, z in ((65., 0.), (115., 0.), (115., HEIGHT), (65., HEIGHT)))
    edges = [_arc(g, a, b, 65., 115., 0.), g.add_line(b, c), _arc(g, d, c, 65., 115., HEIGHT), g.add_line(d, a)]
    g.add_face(edges, corners=(0, 1, 2, 3), surface=Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), R, HEIGHT,
                                                             start_angle=math.radians(65.), sweep_angle=math.radians(50.)))
    _flat(g, [(-7., -7., 0.), (7., -7., 0.), (7., 7., 0.), (-7., 7., 0.)])
    line = _arc(g, g.add_point(*_at(40.)), g.add_point(*_at(140.)), 40., 140., 0.)
    project.assign_beam(line, "bar")
    np.testing.assert_allclose(np.abs(_web(project, line)), (0., 0., 1.), atol=1e-12)


def test_a_bar_over_a_notch_keeps_its_deck_and_not_a_plate_that_touches_it_in_the_notch():
    """The notch is 100 mm wide and 4 mm deep; the deck holds the other 99 % of the bar, but not its middle."""
    project = _project()
    g = project.geometry
    radius, half = 1000., math.asin(5. / 1000.)
    deck = [(-7., -2., 0.), (7., -2., 0.), (7., 1., 0.), (.05, 1., 0.), (.05, -.004, 0.), (-.05, -.004, 0.), (-.05, 1., 0.), (-7., 1., 0.)]
    g.add_face(g.add_polyline(g.add_points(deck), close=True), surface=Plane((-7., -2., 0.), (14., 0., 0.), (0., 3., 0.)))
    _flat(g, [(-.05, 0., -1.), (.05, 0., -1.), (.05, 0., 1.), (-.05, 0., 1.)])
    start, end = (g.add_point(radius * math.cos(a), radius * math.sin(a) - radius, 0.) for a in (.5 * math.pi - half, .5 * math.pi + half))
    line = g.add_curve(start, end, EllipticArc((0., -radius, 0.), (radius, 0., 0.), (0., radius, 0.), .5 * math.pi - half, 2. * half))
    project.assign_beam(line, "bar")
    np.testing.assert_allclose(np.abs(_web(project, line)), (0., 0., 1.), atol=1e-12)


@pytest.mark.parametrize("bulkhead", ["through the ends", "through the middle"])
def test_a_half_ring_inside_a_cylinder_takes_the_shell_and_not_a_bulkhead(bulkhead):
    project = _project()
    g = project.geometry
    x, y = ((7., 0.), (0., 7.))[bulkhead == "through the middle"]
    _flat(g, [(-x, -y, -1.), (x, y, -1.), (x, y, HEIGHT + 1.), (-x, -y, HEIGHT + 1.)])
    a, b, c, d = (g.add_point(*_at(angle, z)) for angle, z in ((-10., 0.), (190., 0.), (190., HEIGHT), (-10., HEIGHT)))
    edges = [_arc(g, a, b, -10., 190., 0.), g.add_line(b, c), _arc(g, d, c, -10., 190., HEIGHT), g.add_line(d, a)]
    g.add_face(edges, corners=(0, 1, 2, 3), surface=Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), R, HEIGHT,
                                                             start_angle=math.radians(-10.), sweep_angle=math.radians(200.)))
    z = .5 * HEIGHT
    line = _arc(g, g.add_point(*_at(0., z)), g.add_point(*_at(180., z)), 0., 180., z)
    project.assign_beam(line, "bar")
    np.testing.assert_allclose(np.abs(_web(project, line)), (0., 1., 0.), atol=1e-9)


def test_a_curved_bar_takes_the_plate_that_it_follows_farthest_if_the_one_between_its_ends_is_not_its_own():
    """In the order of their numbers: an inclined plate between the ends, a narrow strip there, a shell for half the bar, a wide deck."""
    for deck, best in ((False, "shell"), (True, "deck")):
        project = _project()
        g = project.geometry
        low = R * math.sin(math.radians(40.))
        _flat(g, [(-7., low - .5, -.5), (7., low - .5, -.5), (7., low + .5, .5), (-7., low + .5, .5)])
        _flat(g, [(-.05, 3., 0.), (.05, 3., 0.), (.05, 7., 0.), (-.05, 7., 0.)])
        a, b, c, d = (g.add_point(*_at(angle, z)) for angle, z in ((65., 0.), (115., 0.), (115., HEIGHT), (65., HEIGHT)))
        edges = [_arc(g, a, b, 65., 115., 0.), g.add_line(b, c), _arc(g, d, c, 65., 115., HEIGHT), g.add_line(d, a)]
        g.add_face(edges, corners=(0, 1, 2, 3), surface=Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), R, HEIGHT,
                                                                 start_angle=math.radians(65.), sweep_angle=math.radians(50.)))
        if deck:
            _flat(g, [(-7., 4., 0.), (7., 4., 0.), (7., 7., 0.), (-7., 7., 0.)])
        line = _arc(g, g.add_point(*_at(40.)), g.add_point(*_at(140.)), 40., 140., 0.)
        project.assign_beam(line, "bar")
        np.testing.assert_allclose(np.abs(_web(project, line)), (0., 1., 0.) if best == "shell" else (0., 0., 1.), atol=1e-9)


def test_a_bar_through_a_curved_plate_takes_the_direction_at_its_own_middle_if_the_plate_is_there():
    """Half an ellipse between two points of the cylinder at 20 degrees, that comes back to it only at its middle, at 90 degrees."""
    project, _face, _edges = _half_cylinder()
    g = project.geometry
    foot, top = np.array(_at(20., .5 * HEIGHT)), np.array(_at(90., .5 * HEIGHT))
    line = g.add_curve(g.add_point(*(foot - (0., 0., 1.))), g.add_point(*(foot + (0., 0., 1.))),
                       EllipticArc(tuple(foot), (0., 0., -1.), tuple(top - foot), 0., math.pi))
    project.assign_beam(line, "bar")
    np.testing.assert_allclose(np.abs(_web(project, line)), (0., 1., 0.), atol=1e-9)


def test_a_curved_bar_around_the_tip_of_a_cone_keeps_a_direction():
    """The tip lies between the ends of the bar, and a cone has no normal there."""
    project = _project()
    g = project.geometry
    sweep = math.radians(60.)
    tip, a, b = g.add_point(0., 0., 0.), g.add_point(2., 0., 2.), g.add_point(2. * math.cos(sweep), 2. * math.sin(sweep), 2.)
    arc = g.add_curve(a, b, EllipticArc((0., 0., 2.), (2., 0., 0.), (0., 2., 0.), 0., sweep))
    face = g.add_face([g.add_line(tip, a), arc, g.add_line(b, tip)], surface=Cone(
        (0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 0., 2., 2., start_angle=0., sweep_angle=sweep))
    line = g.add_curve(g.add_point(1., 0., 0.), g.add_point(-1., 0., 0.),
                       EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., math.pi))
    project.assign_beam(line, "bar")
    normal = g.face_normal(face, .5, .5)
    across = normal - normal[0] * np.array([1., 0., 0.])
    np.testing.assert_allclose(_web(project, line), across / float(np.linalg.norm(across)), atol=1e-12)


@pytest.mark.parametrize("curved", (True, False))
def test_a_bar_with_its_own_middle_on_the_tip_of_a_cone_keeps_a_direction(curved):
    """The plate has no normal there, so the bar has that of the middle of its surface, as before."""
    project = _project()
    g = project.geometry
    tip, a, b = g.add_point(0., 0., 0.), g.add_point(2., 0., 2.), g.add_point(0., 2., 2.)
    arc = g.add_curve(a, b, EllipticArc((0., 0., 2.), (2., 0., 0.), (0., 2., 0.), 0., math.pi / 2))
    face = g.add_face([g.add_line(tip, a), arc, g.add_line(b, tip)], surface=Cone(
        (0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 0., 2., 2., start_angle=0., sweep_angle=math.pi / 2))
    if curved:                       # both the middle of the bar and that of the line between its ends lie on the cone
        c = np.array([1., 1., math.sqrt(2.)])
        curve = EllipticArc(tuple(c), tuple(-c), (1., -1., 0.), -math.pi / 2, math.pi)
        line = g.add_curve(g.add_point(*curve.evaluate(0.)), g.add_point(*curve.evaluate(1.)), curve)
        np.testing.assert_allclose(g.sample_edge(line, np.array([.5]))[0], (0., 0., 0.), atol=1e-12)
    else:
        line = g.add_line(g.add_point(1., 0., 0.), g.add_point(-1., 0., 0.))
    ends = g.sample_edge(line, np.array([0., 1.]))
    axis = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    normal = g.face_normal(face, .5, .5)
    across = normal - float(normal @ axis) * axis
    np.testing.assert_allclose(_web(project, line), across / float(np.linalg.norm(across)), atol=1e-12)


CONES = (((1., 1., 0.), (0., 0., 1.)), ((1., 2., 2.), (0., 1., -1.)), ((-1., 2., 0.), (2., 1., 0.)), ((2., 1., 2.), (1., 0., -1.)))


def _tilted_cone(directions, tip_first):
    """A quarter of a cone, its tip, the ends of its wide side and the arc between them."""
    cone = Cone((0., 0., 0.), *directions, *((0., 2.) if tip_first else (2., 0.)), 2., start_angle=0., sweep_angle=math.pi / 2)
    wide = 1. if tip_first else 0.
    tip, a, b = (cone.evaluate(*at) for at in ((0., 1. - wide), (0., wide), (1., wide)))
    centre = cone.origin + wide * 2. * cone.axis
    return cone, tip, a, b, EllipticArc(tuple(centre), tuple(a - centre), tuple(b - centre), 0., math.pi / 2)


@pytest.mark.parametrize("tip_first", (True, False))
@pytest.mark.parametrize("curved", (True, False))
def test_rounding_at_the_tip_of_a_cone_does_not_choose_the_direction(curved, tip_first):
    """Beside the tip of a tilted cone, by the last bit, there is a normal, but any around the cone."""
    for directions in CONES:
        project = _project()
        g = project.geometry
        cone, tip, a, b, arc = _tilted_cone(directions, tip_first)
        points = [g.add_point(*at) for at in (tip, a, b)]
        face = g.add_face([g.add_line(points[0], points[1]), g.add_curve(points[1], points[2], arc), g.add_line(points[2], points[0])], surface=cone)
        along = cone.radial_direction
        ends = [g.add_point(*(tip + side * along)) for side in (-1., 1.)]
        if curved:                   # the line between its ends has its middle on the tip
            line = g.add_curve(*ends, EllipticArc(tuple(tip), tuple(-along), tuple((1. if tip_first else -1.) * -cone.axis), 0., math.pi))
        else:
            line = g.add_line(*ends)
        normal = g.face_normal(face, .5, .5)
        across = normal - float(normal @ along) * along
        np.testing.assert_allclose(_web(project, line), across / float(np.linalg.norm(across)), atol=1e-9, err_msg=str(directions))


@pytest.mark.parametrize("tip_first", (True, False))
def test_an_edge_with_its_middle_on_the_tip_of_a_cone_needs_a_direction(tip_first):
    for directions in CONES:
        project = _project()
        g = project.geometry
        cone, tip, a, b, arc = _tilted_cone(directions, tip_first)
        start, _one, _two, end = rim = [g.add_point(*at) for at in (a, arc.evaluate(1 / 3), arc.evaluate(2 / 3), b)]
        thirds = [g.add_curve(rim[k], rim[k + 1], EllipticArc(arc.center, arc.u_vector, arc.v_vector, k * math.pi / 6, math.pi / 6)) for k in range(3)]
        both = g.add_curve(end, start, NurbsCurve(1, (0., 0., .5, 1., 1.), tuple(tuple(map(float, at)) for at in (b, tip, a))))
        face = g.add_face([*thirds, both], surface=cone)
        project.assign_beam(both, "bar")
        for chart in (None, CoonsSurface()):                    # the tip is there with any local coordinates
            g.set_face_parameterization(face, chart)
            with pytest.raises(ProjectError, match="no single normal .* give the section a web direction"):
                project.beam_section_frame(both)
        g.set_face_parameterization(face, None)
        if not tip_first:            # with a direction, the automatic offset is as before: along it, and half the plate along any normal there
            project.assign_plate(face, "skin")
            project.beam_sections["bar"] = BeamSection("bar", "Flatbar", "S355", flange_width=.014, flange_thickness=.3,
                                                       offset_mode="automatic", web_direction=(0., 0., 1.))
            web = project.beam_section_frame(both)[2]
            assert float(np.linalg.norm(project.beam_offset_vector(both) - .15 * web)) == pytest.approx(.01)


@pytest.mark.parametrize("last_bit", (False, True))
@pytest.mark.parametrize("tip_first", (True, False))
def test_the_offset_at_the_tip_of_a_cone_does_not_depend_on_the_last_bit(monkeypatch, tip_first, last_bit):
    """Rounding decides whether the local coordinates are exactly on the tip, where the cone itself has no normal."""
    for directions in CONES:
        project = _project()
        g = project.geometry
        cone, tip, a, b, arc = _tilted_cone(directions, tip_first)
        start, _one, _two, end = rim = [g.add_point(*at) for at in (a, arc.evaluate(1 / 3), arc.evaluate(2 / 3), b)]
        thirds = [g.add_curve(rim[k], rim[k + 1], EllipticArc(arc.center, arc.u_vector, arc.v_vector, k * math.pi / 6, math.pi / 6)) for k in range(3)]
        both = g.add_curve(end, start, NurbsCurve(1, (0., 0., .5, 1., 1.), tuple(tuple(map(float, at)) for at in (b, tip, a))))
        face = g.add_face([*thirds, both], surface=cone)
        project.assign_plate(face, "skin")
        project.assign_beam(both, "bar")
        project.beam_sections["bar"] = BeamSection("bar", "Flatbar", "S355", flange_width=.014, flange_thickness=.3,
                                                   offset_mode="automatic", web_direction=(0., 0., 1.))
        end_of_cone = 0. if tip_first else 1.
        beside = float(np.nextafter(end_of_cone, .5)) if last_bit and not tip_first else 2.**-53 if last_bit else end_of_cone
        for u in (0., .25, 1.):
            monkeypatch.setattr(type(g), "face_local_uv", lambda self, face_id, point, u=u: (u, beside))
            web = project.beam_section_frame(both)[2]
            half = project.beam_offset_vector(both) - .15 * web
            out = cone.evaluate(u, 1. - end_of_cone) - tip
            inside = np.cross(np.cross(cone.axis, out), out)        # square to the line from the tip, and to the circle
            inside /= np.linalg.norm(inside)
            np.testing.assert_allclose(half, math.copysign(.01, float(half @ inside)) * inside, atol=1e-12)
            monkeypatch.undo()


def _pointed_plate(controls, beside, move=(0., 0., 0.), wide=1., weights=None, **section):
    """A NURBS plate that ends in a point at v = 0, up to v = ``wide``, with an edge whose middle is ``beside`` from it in v."""
    project = _project(**section)
    g = project.geometry
    surface = NurbsSurface(2, len(controls[0]) - 1, (0., 0., 0., 1., 1., 1.), (0.,) * len(controls[0]) + (1.,) * len(controls[0]),
                           tuple(tuple(tuple(float(a + b) for a, b in zip(at, move)) for at in row) for row in controls),
                           None if weights is None else (weights,) * 3)
    chart = ((0., wide), (.5, wide), (1., wide))
    points = [g.add_point(*map(float, surface.exact_point(*at))) for at in chart]
    edges = [g.add_curve(points[i], points[i + 1], CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), chart[i:i + 2]))) for i in (0, 1)]
    edges.append(g.add_curve(points[2], points[0], CurveOnSurface(surface, NurbsCurve(1, (0., 0., .5, 1., 1.), (chart[2], (.5, beside), chart[0])))))
    project.assign_plate(g.add_face(edges, surface=surface), "skin")
    project.assign_beam(edges[-1], "bar")
    return project, edges[-1]


@pytest.mark.parametrize("move", (0., 24., 100.))
@pytest.mark.parametrize("beside", (8e-9, 1e-8, 1e-6, 1e-3))
def test_a_smooth_plate_that_ends_in_a_point_keeps_its_offset_wherever_it_lies(move, beside):
    """x = v (1 - u), y = v u, z = x^2 + y^2: all normals at the point are the same one."""
    controls = [[(0., 0., 0.), (.5 * (1. - u), .5 * u, 0.), (1. - u, u, z)] for u, z in ((0., 1.), (.5, 0.), (1., 1.))]
    project, edge = _pointed_plate(controls, beside, (move, move, 0.), offset_mode="automatic", web_direction=(0., 0., -1.))
    np.testing.assert_allclose(project.beam_offset_vector(edge), (0., 0., -.16), atol=2e-3 * .16 if beside < 1e-3 else .001)


def test_a_smooth_plate_with_a_very_uneven_parameterization_keeps_its_offset():
    """Only a cone is asked for its tip; how another surface changes near a point says nothing certain."""
    controls = [[(0., 0., 0.), (.5 * (1. - u), .5 * u, 0.), (1. - u, u, 2. * z)] for u, z in ((0., 1.), (.5, 0.), (1., 1.))]
    project, edge = _pointed_plate(controls, 1.250000006234375e-11, wide=.01 / 396.01, weights=(1., 400., 160000.),
                                   offset_mode="automatic", web_direction=(0., 0., -1.))
    np.testing.assert_allclose(project.beam_offset_vector(edge), (0., 0., -.16), atol=1e-4)


def test_a_plate_that_ends_in_a_point_names_the_reason_when_a_direction_is_needed():
    controls = [[(0., 0., 0.), at] for at in ((1., 0., 1.), (1., 1., 1.), (0., 1., 1.))]
    project, edge = _pointed_plate(controls, 0.)
    with pytest.raises(ProjectError, match="degenerate normal") as refusal:
        project.beam_section_frame(edge)
    assert "give the section a web direction" in str(refusal.value) and "inverse" not in str(refusal.value)


def test_beside_the_tip_of_a_cone_the_direction_is_that_of_the_place():
    """A micrometre from the tip there is one normal, and it is taken."""
    project = _project()
    g = project.geometry
    cone, tip, a, b, arc = _tilted_cone(CONES[0], True)
    points = [g.add_point(*at) for at in (tip, a, b)]
    face = g.add_face([g.add_line(points[0], points[1]), g.add_curve(points[1], points[2], arc), g.add_line(points[2], points[0])], surface=cone)
    at = cone.evaluate(.2, 1e-6)
    line = g.add_line(*(g.add_point(*(at + side * cone.circumferential_direction)) for side in (-1., 1.)))
    normal, axis = g.face_normal(face, .2, .5), cone.circumferential_direction
    across = normal - float(normal @ axis) * axis
    np.testing.assert_allclose(_web(project, line), across / float(np.linalg.norm(across)), atol=1e-6)


def test_a_nurbs_plate_at_the_middle_of_a_curved_bar_does_not_stop_the_search():
    """Such a plate cannot tell whether it holds a point. With the plates near a point given, as in the Panels view, it was not asked."""
    project = _project()
    g = project.geometry
    corners = ((-.25, .8, -.1), (.25, .8, .1), (.25, 1.2, -.15), (-.25, 1.2, .15))
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), ((corners[0], corners[3]), (corners[1], corners[2])))
    chart = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    points = [g.add_point(*map(float, surface.exact_point(*at))) for at in chart]
    face = g.add_face([g.add_curve(points[i], points[(i + 1) % 4], CurveOnSurface(
        surface, NurbsCurve(1, (0., 0., 1., 1.), (chart[i], chart[(i + 1) % 4])))) for i in range(4)], surface=surface)
    line = g.add_curve(g.add_point(1., 0., 0.), g.add_point(-1., 0., 0.),
                       EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., math.pi))
    project.assign_beam(line, "bar")
    axes = project.beam_section_frame(line, near=lambda point: [face] if point[1] > .5 else [])
    np.testing.assert_allclose(np.abs(axes[2]), (0., 0., 1.), atol=1e-12)             # that of a free beam, as before


def test_a_plate_crossed_three_times_is_not_the_plate_of_the_bar():
    """x(t) = (t - .2)(t - .5)(t - .65), y(t) = 2 t - 1, z(t) = 4 t (1 - t): the bar crosses x = 0 at those three places."""
    project = _project()
    g = project.geometry
    _flat(g, [(0., -2., -2.), (0., 2., -2.), (0., 2., 2.), (0., -2., 2.)])
    under = _flat(g, [(-2., -2., 0.), (2., -2., 0.), (2., 2., 0.), (-2., 2., 0.)])

    def x(t):
        return (t - .2) * (t - .5) * (t - .65)

    ends, slopes = (x(0.), x(1.)), (.2 * .5 + .2 * .65 + .5 * .65, .8 * .5 + .8 * .35 + .5 * .35)
    controls = ((ends[0], -1., 0.), (ends[0] + slopes[0] / 3., -1. / 3., 4. / 3.), (ends[1] - slopes[1] / 3., 1. / 3., 4. / 3.),
                (ends[1], 1., 0.))
    line = g.add_curve(g.add_point(*controls[0]), g.add_point(*controls[-1]), NurbsCurve(3, (0.,) * 4 + (1.,) * 4, controls))
    np.testing.assert_allclose(g.sample_edge(line, np.array([.2, .5, .65]))[:, 0], 0., atol=1e-12)
    project.assign_beam(line, "bar")
    normal, axis = g.face_normal(under, .5, .5), np.subtract(controls[-1], controls[0])
    across = normal - float(normal @ axis) / float(axis @ axis) * axis
    np.testing.assert_allclose(_web(project, line), across / float(np.linalg.norm(across)), atol=1e-9)


@pytest.mark.parametrize("angle", [60., 90.])
def test_a_curved_bar_that_leaves_a_curved_plate_takes_the_direction_where_that_plate_was_found(angle):
    """The bar bulges out of the cylinder between two points above each other; its own middle is beside the plate."""
    project, _face, _edges = _half_cylinder()
    g = project.geometry
    out = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle)), 0.])
    side = .3 * out + np.array([-out[1], out[0], 0.])
    middle = R * out + np.array([0., 0., .5 * HEIGHT])
    ends = [middle - np.array([0., 0., 1.]), middle + np.array([0., 0., 1.])]
    line = g.add_curve(g.add_point(*ends[0]), g.add_point(*ends[1]), EllipticArc(tuple(middle), (0., 0., -1.), tuple(side), 0., math.pi))
    project.assign_beam(line, "bar")
    web = _web(project, line)
    np.testing.assert_allclose(np.abs(web @ out), 1., atol=1e-9)


def test_a_flat_plate_needs_no_search_for_the_place_of_the_beam(monkeypatch):
    """The mesh drawing asks for the direction once per beam element, so flat plates must stay quick."""
    project = _project()
    g = project.geometry
    edges = g.add_polyline(g.add_points([(0., 0., 0.), (3., 0., 1.), (3., 2., 1.), (0., 2., 0.)]), close=True)
    face = g.add_face(edges)
    project.assign_beam(edges[0], "bar")

    def refuse(*_args, **_kwargs):
        raise AssertionError("searched")

    for name in ("face_local_uv", "face_normal_many", "project_to_face"):
        monkeypatch.setattr(g, name, refuse)
    np.testing.assert_allclose(_web(project, edges[0]), g.face_normal(face, .5, .5), atol=1e-12)


def _with_old_mesh(offset_mode, web=None, recorded=True):
    """A model whose mesh record comes from the program before the correction: no rule, and the offsets of that time."""
    from types import SimpleNamespace
    from anyfem.application.mesh_publication import _model_hash, recorded_beam_offsets

    project, _face, _edges = _half_cylinder(offset_mode=offset_mode, web_direction=web, attachment_side="back",
                                             eccentricity=.1 if offset_mode == "manual" else 0.)
    g = project.geometry
    line = g.add_line(g.add_point(*_at(40.)), g.add_point(*_at(40., HEIGHT)))
    project.assign_beam(line, "bar")
    offsets = recorded_beam_offsets(project)
    return project, line, offsets, SimpleNamespace(
        kind="generated", source_model_hash=_model_hash(project), summary={"beam_offsets": dict(offsets)} if recorded else {})


def test_a_saved_mesh_with_the_old_offsets_is_out_of_date_although_the_model_is_unchanged():
    from anyfem.application.mesh_publication import BEAM_OFFSETS_RULE, beam_offsets_changed

    project, line, offsets, record = _with_old_mesh("automatic")
    assert not beam_offsets_changed(project, record)                    # the same offsets: a flat plate, or given directions
    record.summary["beam_offsets"][str(line)] = [value + 1e-13 for value in offsets[str(line)]]
    assert not beam_offsets_changed(project, record)                    # rounding of another version
    record.summary["beam_offsets"][str(line)] = [.15, 0., 0.]
    assert beam_offsets_changed(project, record)
    for damaged in (.15, [], offsets[str(line)][:2]):
        record.summary["beam_offsets"][str(line)] = damaged
        assert beam_offsets_changed(project, record)
    record.summary["beam_offsets_rule"] = BEAM_OFFSETS_RULE             # of this version: the model decides
    assert not beam_offsets_changed(project, record)


@pytest.mark.parametrize("offset_mode, web, changed", [
    ("automatic", None, True), ("manual", None, True), ("centerline", None, False), ("automatic", (-1., -1., 0.), False)])
def test_a_saved_mesh_without_offsets_is_out_of_date_only_where_the_correction_can_matter(offset_mode, web, changed):
    from anyfem.application.mesh_publication import beam_offsets_changed

    project, _line, _offsets, record = _with_old_mesh(offset_mode, web, recorded=False)
    assert beam_offsets_changed(project, record) is changed


def test_a_saved_flat_model_without_offsets_stays_up_to_date():
    from types import SimpleNamespace
    from anyfem.application.mesh_publication import _model_hash, beam_offsets_changed

    project = _project(offset_mode="automatic")
    g = project.geometry
    edges = g.add_polyline(g.add_points([(0., 0., 0.), (3., 0., 1.), (3., 2., 1.), (0., 2., 0.)]), close=True)
    project.assign_plate(g.add_face(edges), "skin")
    project.assign_beam(edges[0], "bar")
    record = SimpleNamespace(kind="generated", source_model_hash=_model_hash(project), summary={})
    assert not beam_offsets_changed(project, record)
    arc = g.add_curve(g.add_point(5., 0., 0.), g.add_point(0., 5., 0.), EllipticArc(
        (0., 0., 0.), (5., 0., 0.), (0., 5., 0.), 0., .5 * math.pi))
    project.assign_beam(arc, "bar")                                         # on no plate: the direction is as before
    record.source_model_hash = _model_hash(project)
    assert not beam_offsets_changed(project, record)


@pytest.mark.parametrize("eccentricity", (0., .1))
def test_a_saved_mesh_without_offsets_is_not_judged_by_a_beam_on_its_line(eccentricity):
    """Without eccentricity the direction does not matter to the mesh."""
    from types import SimpleNamespace
    from anyfem.application.mesh_publication import _model_hash, beam_offsets_changed

    for how in ({"attachment_side": "back"}, {"rotation_deg": 30.}):
        project, _face, _edges = _half_cylinder(offset_mode="manual", eccentricity=eccentricity, **how)
        g = project.geometry
        project.assign_beam(g.add_line(g.add_point(*_at(40.)), g.add_point(*_at(40., HEIGHT))), "bar")
        record = SimpleNamespace(kind="generated", source_model_hash=_model_hash(project), summary={})
        assert beam_offsets_changed(project, record) is bool(eccentricity)


def test_the_normal_at_an_edge_counts_where_the_coordinates_stand_still_in_the_middle():
    """The long edges stop for a moment at half their length, so that the local coordinates of the plate have no normal in its middle."""
    project = _project(offset_mode="manual", eccentricity=.1, attachment_side="back")
    g = project.geometry
    a, b, c, d = (g.add_point(*at) for at in ((0., 0., 0.), (2., 0., 0.), (2., 2., 0.), (0., 2., 0.)))
    along = lambda y: NurbsCurve(2, (0., 0., 0., .5, .5, 1., 1., 1.), tuple((x, y, 0.) for x in (0., 1., 1., 1., 2.)))
    end = lambda x: NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((x, 0., 0.), (x, 1., 1.), (x, 2., 0.)))
    edges = [g.add_curve(a, b, along(0.)), g.add_curve(b, c, end(2.)), g.add_curve(d, c, along(2.)), g.add_curve(a, d, end(0.))]
    face = g.add_face(edges)
    project.assign_plate(face, "skin")
    up = math.copysign(1., float(g.face_normal(face, .5, .5)[2]))
    for edge in (edges[1], edges[3]):
        np.testing.assert_allclose(_web(project, edge), (0., 0., -up), atol=1e-9)
        np.testing.assert_allclose(project.beam_offset_vector(edge), (0., 0., -.1 * up), atol=1e-9)


@pytest.mark.parametrize("plates", ("none", "flat", "flat, and a curved one without beams"))
def test_a_saved_mesh_without_offsets_is_judged_by_its_own_beams(plates):
    """Curved beams and curved plates are no reason by themselves: only a beam whose direction changed is."""
    from types import SimpleNamespace
    from anyfem.application.mesh_publication import _model_hash, beam_offsets_changed

    project, face, (bent, *_rest) = (_half_cylinder(offset_mode="automatic") if "curved" in plates
                                     else (_project(offset_mode="automatic"), None, (None,)))
    g = project.geometry
    if "flat" in plates:
        deck = g.add_polyline(g.add_points([(-9., -9., 9.), (9., -9., 9.), (9., 9., 9.), (-9., 9., 9.)]), close=True)
        project.assign_plate(g.add_face(deck), "skin")
        project.assign_beam(deck[0], "bar")
    ends = g.add_points([(4., 0., 9.), (0., 4., 9.)])                       # a bent beam on the deck, if there is one
    project.assign_beam(g.add_arc(ends[0], g.add_point(4. * math.sqrt(.5), 4. * math.sqrt(.5), 9.), ends[1]), "bar")
    project.assign_beam(g.add_line(g.add_point(20., 0., 0.), g.add_point(20., 0., 4.)), "bar")
    changed = lambda: beam_offsets_changed(
        project, SimpleNamespace(kind="generated", source_model_hash=_model_hash(project), summary={}))
    assert not changed()
    if face is not None:
        assert float(_web(project, bent) @ project.geometry.face_normal(face, .5, .5)) < .999   # another normal, but the same web and offset
        assert not changed()
        project.assign_beam(g.add_line(g.add_point(*_at(40.)), g.add_point(*_at(40., HEIGHT))), "bar")
        assert changed()


def test_a_new_mesh_records_the_rule(tmp_path):
    from test_beam_offset_section_edits import _active, _session

    session, project, _edges = _session(tmp_path)
    session.close()
    from anyfem.application.mesh_publication import BEAM_OFFSETS_RULE

    assert _active(project).summary["beam_offsets_rule"] == BEAM_OFFSETS_RULE
