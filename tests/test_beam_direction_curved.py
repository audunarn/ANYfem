"""The automatic web direction of a beam is the normal of its plate at the beam, also where the plate is curved."""
import math

import numpy as np
import pytest

from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.surfaces import Cone, Cylinder, Plane
from anygeometry.operations import trim_face

from anyfem.model.materials import steel
from anyfem.model.project import Project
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
        np.testing.assert_allclose(_web(project, line), sign * normal, atol=1e-9)


def test_a_curved_bar_on_a_flat_plate_finds_its_plate_beside_an_opening():
    """The middle between the ends of the bar lies in the opening, which is no plate."""
    project = _project()
    g = project.geometry
    outer = g.add_polyline(g.add_points([(-2., -2., 0.), (2., -2., 0.), (2., 2., 0.), (-2., 2., 0.)]), close=True)
    inner = g.add_polyline(g.add_points([(-.9, -.6, 0.), (-.9, .6, 0.), (.9, .6, 0.), (.9, -.6, 0.)]), close=True)
    face = g.add_face(outer, surface=Plane((-2., -2., 0.), (4., 0., 0.), (0., 4., 0.)))
    trim_face(g, face, [[OrientedEdge(edge, True) for edge in inner]])
    start, end = g.add_point(1.2, 0., 0.), g.add_point(-1.2, 0., 0.)
    line = g.add_curve(start, end, EllipticArc((0., 0., 0.), (1.2, 0., 0.), (0., 1.2, 0.), 0., math.pi))
    np.testing.assert_allclose(_web(project, line), g.face_normal(face, .5, .5), atol=1e-12)


def test_a_flat_plate_gives_the_same_direction_to_the_last_bit():
    project = _project()
    g = project.geometry
    points = np.array([(0., 0., 0.), (3., .1, .7), (3.3, 2.9, 1.1)])
    points = np.vstack([points, points[0] + points[2] - points[1]])
    edges = g.add_polyline(g.add_points(points), close=True)
    face = g.add_face(edges, surface=Plane(points[0], points[1] - points[0], points[3] - points[0]))
    normal = g.face_normal(face, .5, .5)
    line = g.add_line(g.add_point(*(.8 * points[0] + .2 * points[1])), g.add_point(*(.8 * points[3] + .2 * points[2])))
    for edge in (*edges, line):
        p, q = g.sample_edge(edge, np.array([0., 1.]))
        axis = (q - p) / float(np.linalg.norm(q - p))
        expected = normal - float(normal @ axis) * axis
        assert np.array_equal(_web(project, edge), expected / float(np.linalg.norm(expected)))
