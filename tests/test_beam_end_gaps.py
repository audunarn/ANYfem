"""Beam ends that stop a small gap off a plate are listed as a warning; the model and the mesh stay as they are."""
from dataclasses import replace
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry import EntityRef, GeometryModel, OrientedEdge, Plane
from anygeometry.nurbs import NurbsCurve
from anygeometry.extrusions import EllipseDirectrix
from anygeometry.surfaces import Cylinder, ExtrudedSurface
from anyfem import commands
from anyfem.beam_end_gaps import (BeamEndGap, ENDS_NAMED, beam_end_gaps, beam_end_summary, beam_end_warning, checked_beam_end_gaps,
                                  project_beam_end_gaps, unjoined_beam_ends)
from anyfem.mesh_jobs import MeshSettings, MeshTaskManager
from anyfem.model import Project, steel
from anyfem.model.sections import BeamSection


def deck(*beams, turned=False, extra=(), stored=True):
    """A 10 x 10 plate with beams given by points; equal points are one. The model, the beam edges and the plate."""
    model, points = GeometryModel(), {}
    axes = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0] if turned else np.eye(3)

    def point(place):
        if place not in points:
            points[place] = model.add_point(*(axes @ np.array(place, float) + (7 * turned, -3 * turned, 2 * turned)))
        return points[place]

    def plate(corners):
        lines = [model.add_line(point(a), point(b)) for a, b in zip(corners, corners[1:] + corners[:1])]
        o, u, v = (np.array(model.vertex_position(point(corners[k]))) for k in (0, 1, 3))
        return model.add_face(lines, surface=Plane(tuple(o), tuple(u - o), tuple(v - o)) if stored else None)

    faces = [plate(corners) for corners in ([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)], *extra)]
    edges = [model.add_line(point(a), point(b)) for path in beams for a, b in zip(path, path[1:])]
    return model, edges, faces


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize("gap", [5e-9, 1e-6, 4e-4, 9.9e-4])
@pytest.mark.parametrize("end, away", [((3, 5, 1), (3, 5, 3)), ((10, 5, 1), (12, 5, 4)), ((3, 5, 1), (6, 5, 1)), ((3, 5, 1), (13, 5, 2))])
def test_an_end_above_the_plate(end, away, gap, stored, turned):
    """A column, a brace at the side, and a beam that runs beside the plate (both of its ends are off by the gap)."""
    low = (*end[:2], gap)
    far = (*away[:2], gap if away[2] == end[2] else away[2])
    model, (edge,), (face,) = deck((far, low), turned=turned, stored=stored)
    found = beam_end_gaps(model, [edge])
    assert len(found) == (2 if far[2] == gap else 1)
    assert all(item.edges == (edge,) and item.face == face and math.isclose(item.gap, gap, rel_tol=1e-4) for item in found)
    assert model.edges[edge].end in {item.point for item in found}


@pytest.mark.parametrize("start", [(10 + 5e-4, 5, 0), (10 + 3e-4, 10 + 4e-4, 0)])
def test_an_end_beside_the_plate_in_its_plane(start):
    model, (edge,), (face,) = deck((start, (15, 12, 0)))
    (item,) = beam_end_gaps(model, [edge])
    assert item.gap == pytest.approx(5e-4) and item.face == face and item.position == start


def test_what_is_connected_or_clearly_apart_is_not_listed():
    apart = ((2, 2, 1e-3), (2, 2, 3))                       # not less than the limit
    on = ((3, 3, 0), (3, 3, 3)), ((10, 5, 0), (15, 5, 0)), ((10, 10, 0), (12, 12, 0)), ((0, 4, 0), (0, 4, 2))
    through = ((5, 5, -5e-4), (5, 5, 3)), ((6, 5, -5e-4), (9, 5, .02)), ((10 + 5e-4, 7, 0), (4, 7, 0))    # sticks out
    stiffener, one_beam = ((0, 8, 0), (10, 8, 0)), ((1, 1, 2), (1, 1, 1), (1, 1, 0))
    model, edges, _faces = deck(apart, *on, *through, stiffener, one_beam)
    assert beam_end_gaps(model, edges) == ()
    assert beam_end_warning(()) is None


def test_a_beam_that_only_passes_the_corner_is_listed():
    """It turns around the corner within the limit without touching the plate."""
    model, (edge,), _faces = deck(((10 + 6e-4, 10 - 2e-4, 0), (10 - 2e-4 - 3, 10 + 6e-4 + 3, 0)))
    (item,) = beam_end_gaps(model, [edge])
    assert item.gap == pytest.approx(6e-4) and item.point == model.edges[edge].start


def test_an_end_that_stands_on_another_plate_is_not_listed():
    """The upright plate stands on the deck; the column stands on the deck half a millimetre from it."""
    wall = [(5, 0, 0), (5, 10, 0), (5, 10, 4), (5, 0, 4)]
    model, edges, _faces = deck(((5 + 5e-4, 5, 0), (6, 5, 3)), extra=[wall])
    assert beam_end_gaps(model, edges) == ()


def test_the_nearest_plate_and_all_beams_of_one_point():
    wall = [(5, 0, -4), (5, 10, -4), (5, 10, 4), (5, 0, 4)]
    end = (5 + 2e-4, 5, 6e-4)
    model, edges, faces = deck((end, (8, 5, 3)), (end, (8, 7, 3)), extra=[wall])
    (item,) = beam_end_gaps(model, edges)
    assert item.face == faces[1] and item.edges == tuple(edges) and item.gap == pytest.approx(2e-4)


def test_a_joint_inside_a_straight_beam_is_not_an_end():
    model, edges, _faces = deck(((3, 5, 5e-4), (5, 5, 5e-4), (7, 5, 5e-4)))
    assert [item.edges for item in beam_end_gaps(model, edges)] == [(edges[0],), (edges[1],)]


def test_a_plate_that_cannot_be_measured_is_named(monkeypatch):
    from anygeometry import GeometryError

    def refuse(self, face, points):
        raise GeometryError("no")

    model, edges, (deck_face,) = deck(((3, 5, 5e-4), (3, 5, 4)), ((9, 20.5, 1), (9, 30, 1)))
    a, b, c, d, low, high = model.add_points([(8, 20, 0), (10, 20, 0), (10, 21, 0), (8, 21, 0), (9, 20, 1), (9, 21, 1)])
    face = model.add_face([model.add_arc(a, low, b), model.add_line(b, c), model.add_arc(c, high, d), model.add_line(d, a)])
    monkeypatch.setattr(GeometryModel, "project_to_face_many", refuse)
    flat, item = beam_end_gaps(model, edges)
    assert flat.face == deck_face and item.gap is None and f"distance not known from face {face}" in item.text
    text = beam_end_warning([flat, item])
    assert text.startswith("1 beam end(s) stop less than 1 mm") and ". 1 beam end(s) are near a plate whose distance" in text


def test_two_beams_that_meet_at_an_angle_both_end_there():
    model, edges, _faces = deck(((1, 5, .02), (5, 5, 4e-4)), ((5, 5, 4e-4), (9, 5, .02)))         # 5 mm a metre each
    assert [item.edges for item in beam_end_gaps(model, edges)] == [tuple(edges)]


def test_a_beam_that_ends_on_a_straight_one_is_the_only_one_named():
    model, edges, _faces = deck(((1, 5, 4e-4), (5, 5, 4e-4)), ((5, 5, 4e-4), (12, 5, 4e-4)), ((5, 5, 4e-4), (5, 5, 3)))
    model.add_member(edges[:2], name="girder")
    model.add_member(edges[2:], name="post")
    assert [item.edges for item in beam_end_gaps(model, edges)] == [(edges[0],), (edges[2],)]


def test_two_beams_in_one_line_both_end_where_they_meet():
    model, edges, _faces = deck(((1, 5, .0044), (5, 5, 4e-4)), ((5, 5, 4e-4), (9, 5, .0044)))      # 1 mm a metre each
    for edge, name in zip(edges, ("left", "right")):
        model.add_member([edge], name=name)
    (item,) = beam_end_gaps(model, edges)
    assert (item.edges, item.names) == (tuple(edges), ("left", "right"))


@pytest.mark.parametrize("length, listed", [(.4, False), (4., True)])
def test_a_curved_beam_that_touches_the_plate_near_its_end_is_not_listed(length, listed):
    """z = (8 t - 1)^2 / 2048 touches the plate at an eighth of the length: 50 mm from the end, and 0.5 m."""
    model, _edges, faces = deck()
    middle, end = (1 + length / 2, 5, -7 / 2048), (1 + length, 5, 49 / 2048)
    edge = model.add_curve(model.add_point(1, 5, 1 / 2048), model.add_point(*end),
                           NurbsCurve(2, (0, 0, 0, 1, 1, 1), ((1, 5, 1 / 2048), middle, end)))
    assert abs(model.project_to_face(faces[0], model.sample_edge(edge, np.array([.125]))[0])[2]) < 1e-9
    assert len(beam_end_gaps(model, [edge])) == listed


def test_a_shallow_beam_that_meets_the_plate_far_from_its_end_is_listed():
    model, edges, _faces = deck(((1, 5, 4e-4), (5, 5, -1.2e-3)))                                 # through the plate 1 m on
    assert len(beam_end_gaps(model, edges)) == 1


def test_a_beam_that_meets_another_plate_does_not_hide_the_gap():
    """A post 0.4 mm above the deck and 0.6 mm from a wall, and a brace from the same point through the wall."""
    model, edges, faces = deck(((1, 5, 4e-4), (1, 5, 3)), ((1, 5, 4e-4), (0, 5, 1)),
                               extra=[[(1 - 6e-4, 0, -1), (1 - 6e-4, 10, -1), (1 - 6e-4, 10, 2), (1 - 6e-4, 0, 2)]])
    (item,) = beam_end_gaps(model, edges)
    assert (item.face, item.edges) == (faces[0], tuple(edges)) and item.gap == pytest.approx(4e-4)


def test_two_beams_that_each_miss_another_plate_are_both_listed():
    """A joint 0.4 mm above the deck and 0.6 mm from a wall: one beam goes through the wall, the other through the deck."""
    wall = [(1 - 6e-4, 0, -1), (1 - 6e-4, 10, -1), (1 - 6e-4, 10, 2), (1 - 6e-4, 0, 2)]
    model, edges, faces = deck(((1, 5, 4e-4), (0, 5, 1)), ((1, 5, 4e-4), (3, 5, -1)), extra=[wall])
    assert [(item.edges, item.face) for item in beam_end_gaps(model, edges)] == [((edges[0],), faces[0]), ((edges[1],), faces[1])]


@pytest.mark.parametrize("member", [False, True])
def test_a_bend_is_inside_a_beam(member):
    """A stiffener with its tip 0.4 mm above the deck, a bend after 20 mm, and on the deck 40 mm farther on."""
    model, edges, _faces = deck(((1, 5, 4e-4), (1.02, 5, 4e-4), (1.02, 7, -.0196)))
    if member:
        model.add_member(edges)
    assert len(beam_end_gaps(model, edges)) == (0 if member else 2)


@pytest.mark.parametrize("turn_last", [False, True])
def test_every_corner_counts_whichever_way_the_sides_are_drawn(turn_last):
    model = GeometryModel()
    a, b, c, d = model.add_points([(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 2, 0)])
    model.add_face([model.add_line(a, b), model.add_line(b, c), model.add_line(c, d), model.add_line(*((a, d) if turn_last else (d, a)))],
                   surface=Plane((0, 0, 0), (2, 0, 0), (0, 2, 0)))
    post = model.add_line(model.add_point(.3, 1.5, 4e-4), model.add_point(.3, 1.5, 2))
    assert len(beam_end_gaps(model, [post])) == 1


def test_a_brace_through_the_deck_does_not_hide_the_post_beside_it():
    model, edges, faces = deck(((1, 5, 4e-4), (1, 5, 3)), ((1, 5, 4e-4), (3, 5, -4e-2)))         # the brace is on the deck 20 mm away
    (item,) = beam_end_gaps(model, edges)
    assert (item.face, item.edges) == (faces[0], (edges[0],))


@pytest.mark.parametrize("meets, listed", [(.095, False), (.105, True)])
@pytest.mark.parametrize("member, cuts", [(False, ()), (True, (.02,)), (True, (.02, .05, .0943)), (False, (.02,))])
def test_a_beam_that_is_on_the_plate_near_its_end_is_joined_there(meets, listed, member, cuts):
    """0.4 mm above the deck, down through it; also over a notch of 16 mm, and drawn in several lines."""
    model = GeometryModel()
    corners = [(0, 0), (4, 0), (4, 4), (0, 4), (0, 1.076), (.03, 1.076), (.03, 1.06), (0, 1.06)]
    ring = model.add_points([(*corner, 0) for corner in corners])
    model.add_face([model.add_line(a, b) for a, b in zip(ring, ring[1:] + ring[:1])], surface=Plane((0, 0, 0), (4, 0, 0), (0, 4, 0)))
    ids = model.add_points([(.02, 1 + y, 4e-4 * (1 - y / meets)) for y in (0, *cuts, 3)])
    edges = [model.add_line(a, b) for a, b in zip(ids, ids[1:])]
    if member:
        model.add_member(edges)
    assert len(beam_end_gaps(model, edges)) == listed


@pytest.mark.parametrize("points", [((0, 4e-4), (.01, 4e-4), (1, -9.6e-3)), ((0, 3.84e-4), (.2, -3.997e-4), (.4, 3.6983e-3))])
def test_a_spline_that_is_on_the_plate_near_its_end_is_joined_there(points):
    """Uneven control points (on the deck after 43 mm), and one that touches it 98 mm from the end."""
    model, _edges, _faces = deck()
    if points[0][1] == 3.84e-4:                                             # z = 3.84e-4 (1 - t / .245)^2
        a = 3.84e-4
        points = ((0, a), (.2, a - a / .245), (.4, a * (1 - 1 / .245) ** 2))
    places = [(1 + x, 5, z) for x, z in points]
    edge = model.add_curve(model.add_point(*places[0]), model.add_point(*places[2]), NurbsCurve(2, (0, 0, 0, 1, 1, 1), places))
    assert beam_end_gaps(model, [edge]) == ()


@pytest.mark.parametrize("clip, opening", [(0, False), (.02, False), (0, True)])
def test_flush_posts_on_long_strips_at_an_angle(monkeypatch, clip, opening):
    model, posts, c = GeometryModel(), [], math.sqrt(.5)
    for k in range(40):
        ring = [(c * (x - y), c * (x + y), 0) for x, y in (
            *([(0, .3 * k + clip), (clip, .3 * k)] if clip else [(0, .3 * k)]), (30, .3 * k), (30, .3 * k + .3), (0, .3 * k + .3))]
        plate = model.add_plate(model.add_points(ring))
        if opening:
            middle = np.array((c * (10 - .3 * k - .15), c * (10 + .3 * k + .15), 0))
            left, right, up, down = model.add_points([tuple(middle + way) for way in ((-.05, 0, 0), (.05, 0, 0), (0, .05, 0), (0, -.05, 0))])
            circle = tuple(OrientedEdge(model.add_arc(a, via, b), True) for a, b, via in ((left, right, up), (right, left, down)))
            model._put_entity("face", replace(model.faces[plate], holes=(circle,)))
        for x in (3, 20):
            foot = c * (x - .3 * k - .1), c * (x + .3 * k + .1)
            posts.append(model.add_line(model.add_point(*foot, 0), model.add_point(*foot, 2)))
    asked, measure = [], GeometryModel.project_to_face_many
    monkeypatch.setattr(GeometryModel, "project_to_face_many", lambda self, face, points: asked.append(len(points)) or measure(self, face, points))
    assert beam_end_gaps(model, posts) == () and not asked                         # flat plates are measured by their outline


def test_an_oval_opening_far_away_costs_nothing(monkeypatch):
    """Stiffeners above the deck, and beams beside its straight side: its opening is not measured for all of their length."""
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.flat_plates import FlatPlate
    model = GeometryModel()
    face = model.add_plate(model.add_points([(0, 0, 0), (6, 0, 0), (6, 8, 0), (0, 8, 0)]))
    ring = model.add_points([(3 + .6 * math.cos(k * math.pi / 2), 4 + .35 * math.sin(k * math.pi / 2), 0) for k in range(4)])
    model._put_entity("face", replace(model.faces[face], holes=(tuple(OrientedEdge(model.add_curve(ring[k], ring[(k + 1) % 4], EllipticArc(
        (3.0, 4.0, 0.0), (.6, 0.0, 0.0), (0.0, .35, 0.0), k * math.pi / 2, math.pi / 2)), True) for k in range(4)),)))
    lines = [model.add_line(*model.add_points([(x, y, 4e-4), (x, y + 2, 4e-4)])) for x in (.3, .9, 5.1) for y in (.2, 5.5)]
    lines += [model.add_line(*model.add_points([(x, -4e-4, 0), (x + .5, -4e-4, 0)])) for x in (1, 2, 3)]
    measured, real = [], FlatPlate.nearest
    monkeypatch.setattr(FlatPlate, "nearest", lambda self, points: measured.append(len(points)) or real(self, points))
    assert len(beam_end_gaps(model, lines)) == 18 and sum(measured) < 300
    measured.clear()
    inside = [model.add_line(*model.add_points([(3, 4 + .35 - 4e-4, 0), (3.5, 4 + .35 - 4e-4 - .055, .002)]))]             # close to its rim
    assert len(beam_end_gaps(model, inside)) == 1 and len(measured) < 8


def test_every_beam_end_of_a_joint_is_counted():
    model, edges, _faces = deck(((5, 5, 4e-4), (3, 5, 2)), ((5, 5, 4e-4), (7, 5, 2)))
    assert beam_end_warning(beam_end_gaps(model, edges)).startswith("2 beam end(s) ")


def test_the_warning_near_a_rounded_corner():
    """A plate with a corner of 1 m radius: a post beside the arc, outside the rectangle of the arc's ends, is found."""
    model, h = GeometryModel(), math.sqrt(.5)
    a, b, c, d, e, via = model.add_points([(0, 0, 0), (4, 0, 0), (4, 3, 0), (3, 4, 0), (0, 4, 0), (3 + h, 3 + h, 0)])
    model.add_face([model.add_line(a, b), model.add_line(b, c), model.add_arc(c, via, d), model.add_line(d, e), model.add_line(e, a)],
                   surface=Plane((0, 0, 0), (4, 0, 0), (0, 4, 0)))
    posts = [model.add_line(model.add_point(x, y, 4e-4), model.add_point(x, y, 2)) for x, y in ((3.7, 3.7), (3.75, 3.75), (1, 1))]
    assert [item.edges for item in beam_end_gaps(model, posts)] == [(posts[0],), (posts[2],)]


def test_round_sides_count_as_round():
    """At a hatch of 800 mm and at a rounded corner: 0.4 mm into the opening, 0.4 mm into the plate, on the arc itself."""
    model, _edges, faces = deck()
    left, right, up, down = model.add_points([(4.6, 5, 0), (5.4, 5, 0), (5, 5.4, 0), (5, 4.6, 0)])
    circle = tuple(OrientedEdge(model.add_arc(a, via, b), True) for a, b, via in ((left, right, up), (right, left, down)))
    model._put_entity("face", replace(model.faces[faces[0]], holes=(circle,)))
    posts = []
    for turn in np.linspace(.01, 6.2, 23):
        for radius in (.4 - 4e-4, .4 + 4e-4, .4):
            foot = 5 + radius * math.cos(turn), 5 + radius * math.sin(turn)
            posts.append(model.add_line(model.add_point(*foot, 0), model.add_point(*foot, 2)))
    found = beam_end_gaps(model, posts)
    assert [item.edges for item in found] == [(post,) for post in posts[::3]]
    assert all(item.gap == pytest.approx(4e-4, abs=1e-9) for item in found)


def test_spline_sides_count_as_they_are():
    """A deck corner cut by a spline: 0.4 mm into the plate, 0.4 mm outside, and on the spline itself."""
    model, bow = GeometryModel(), NurbsCurve(2, (0, 0, 0, 1, 1, 1), ((4, 3, 0), (4, 4, 0), (3, 4, 0)))
    a, b, c, d, e = model.add_points([(0, 0, 0), (4, 0, 0), (4, 3, 0), (3, 4, 0), (0, 4, 0)])
    model.add_face([model.add_line(a, b), model.add_line(b, c), model.add_curve(c, d, bow), model.add_line(d, e), model.add_line(e, a)])
    posts = []
    for t in np.linspace(.013, .987, 15):
        place, way = np.array((4 - t * t, 3 + 2 * t - t * t)), np.array((1 - t, t)) / math.hypot(t, 1 - t)
        for off in (4e-4, -4e-4, 0.0):
            foot = place + off * way
            posts.append(model.add_line(model.add_point(*foot, 0), model.add_point(*foot, 2)))
    found = beam_end_gaps(model, posts)
    assert [item.edges for item in found] == [(post,) for post in posts[::3]]
    assert all(item.gap == pytest.approx(4e-4, abs=1e-9) for item in found)


def test_braces_beside_a_shell_are_looked_at_in_few_places(monkeypatch):
    """Two braces that start 0.4 mm off a cylinder and go away from it, one that goes back through it 60 mm further on."""
    from anygeometry.flat_plates import CurvedPlate
    model = GeometryModel()

    def place(turn, height, radius=5.0):
        return model.add_point(radius * math.cos(turn), radius * math.sin(turn), height)

    a, b, c, d = place(0, 0), place(1, 0), place(1, 3), place(0, 3)
    face = model.add_face([model.add_arc(a, place(.5, 0), b), model.add_line(b, c), model.add_arc(c, place(.5, 3), d), model.add_line(d, a)],
                          surface=Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 5.0, 3.0, 0.0, 1.0))
    posts = [model.add_line(place(turn, 1.5, 5 + 4e-4), place(turn + .2, 2.5, 8)) for turn in (.3, .6)]
    posts.append(model.add_line(place(.5, 1, 5 + 4e-4), place(.5, 1.6, 5 - 36e-4)))
    asked = []
    for kind, name in ((GeometryModel, "project_to_face_many"), (CurvedPlate, "nearest"), (CurvedPlate, "at_least")):
        monkeypatch.setattr(kind, name, lambda self, *a, real=getattr(kind, name): asked.append(len(a[-1])) or real(self, *a))
    found = beam_end_gaps(model, posts[:2])
    assert [(item.edges, item.face) for item in found] == [((posts[0],), face), ((posts[1],), face)]
    assert all(item.gap == pytest.approx(4e-4, abs=1e-9) for item in found) and 0 < sum(asked) <= 5, asked
    asked.clear()
    assert beam_end_gaps(model, posts[2:]) == () and 0 < sum(asked) < 1500, asked           # by formula, all in a few calls


def test_stiffeners_beside_a_shell_are_looked_at_once(monkeypatch):
    """Six lines along a cylinder, each 0.4 mm off it over their whole length."""
    model = GeometryModel()

    def place(turn, height, radius=5.0):
        return model.add_point(radius * math.cos(turn), radius * math.sin(turn), height)

    a, b, c, d = place(0, 0), place(1, 0), place(1, 3), place(0, 3)
    model.add_face([model.add_arc(a, place(.5, 0), b), model.add_line(b, c), model.add_arc(c, place(.5, 3), d), model.add_line(d, a)],
                   surface=Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 5.0, 3.0, 0.0, 1.0))
    lines = [model.add_line(place(turn, .5, 5 + 4e-4), place(turn, 2.5, 5 + 4e-4)) for turn in np.linspace(.2, .8, 6)]
    asked, measure = [], GeometryModel.project_to_face_many
    monkeypatch.setattr(GeometryModel, "project_to_face_many", lambda self, face, points: asked.append(len(points)) or measure(self, face, points))
    assert len(beam_end_gaps(model, lines)) == 12 and not asked


def test_ring_stiffeners_above_the_rim_of_a_shell_are_looked_at_once(monkeypatch):
    """Six curved lines on the cylinder of a turned panel, 0.4 mm above its rim; and one that comes down onto it."""
    turned, model = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))[0], GeometryModel()
    turned = turned * np.sign(np.linalg.det(turned))

    def place(turn, height, radius=5.0):
        return model.add_point(*(turned @ (radius * math.cos(turn), radius * math.sin(turn), height)))

    a, b, c, d = place(0, 0), place(1, 0), place(1, 3), place(0, 3)
    face = model.add_face([model.add_arc(a, place(.5, 0), b), model.add_line(b, c), model.add_arc(c, place(.5, 3), d), model.add_line(d, a)],
                          surface=Cylinder((0, 0, 0), turned[:, 2], turned[:, 0], 5.0, 3.0, 0.0, 1.0))
    rings = [model.add_arc(place(turn, 3 + 4e-4), place(turn + .05, 3 + 4e-4), place(turn + .1, 3 + 4e-4)) for turn in np.linspace(.05, .85, 6)]
    asked, measure = [], GeometryModel.project_to_face_many
    monkeypatch.setattr(GeometryModel, "project_to_face_many", lambda self, face, points: asked.append(len(points)) or measure(self, face, points))
    found = beam_end_gaps(model, rings)
    assert len(found) == 12 and not asked and all(item.gap == pytest.approx(4e-4, abs=1e-9) and item.face == face for item in found)
    down = model.add_line(place(.5, 3 + 4e-4), place(.5, 2.9))
    assert beam_end_gaps(model, [down]) == ()


@pytest.mark.parametrize("gap", [4e-4, 2e-5, -2e-5])
def test_a_stiffener_along_a_cylinder_is_not_measured_all_along(gap, monkeypatch):
    """However close: a straight line that stays on one side of the cylinder does not come onto it."""
    from anygeometry.flat_plates import CurvedPlate
    model = GeometryModel()
    place = lambda t, z, r=5.0: model.add_point(r * math.cos(t), r * math.sin(t), z)
    a, b, c, d = place(0, 0), place(.4, 0), place(.4, 3), place(0, 3)
    face = model.add_face([model.add_arc(a, place(.2, 0), b), model.add_line(b, c), model.add_arc(c, place(.2, 3), d), model.add_line(d, a)],
                          surface=Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 5.0, 3.0))
    beams = [model.add_line(place(t, .5, 5 + gap), place(t, 2.5, 5 + gap)) for t in (.1, .2, .3)]
    through = model.add_line(place(.15, .3, 5 + gap), place(.15, .4, 5 - 2 * gap))
    asked, real = [], CurvedPlate.at_least
    monkeypatch.setattr(CurvedPlate, "at_least", lambda self, points: asked.append(len(points)) or real(self, points))
    found = beam_end_gaps(model, beams)
    assert len(found) == 6 and not asked and all(item.gap == pytest.approx(abs(gap), abs=1e-9) and item.face == face for item in found)
    assert beam_end_gaps(model, [through]) == () and asked
    beside = [model.add_line(place(.4 + abs(gap) / 5, .5), place(.4 + abs(gap) / 5, 2.5))]                            # past its straight side
    one, single = [], CurvedPlate.nearest
    monkeypatch.setattr(CurvedPlate, "nearest", lambda self, points: one.append(len(points)) or single(self, points))
    found = beam_end_gaps(model, beside)
    assert len(found) == 2 and len(one) <= 4 and all(item.gap == pytest.approx(abs(gap), abs=1e-9) for item in found)


def test_panels_cut_from_one_hull_are_measured_for_their_own_beams_only(monkeypatch):
    """Every panel keeps the surface of the whole hull, whose box has the ends of all beams."""
    from anygeometry.exact_curves import EllipticArc
    from anyfem import beam_end_gaps as module

    model, beams = GeometryModel(), []
    hull = ExtrudedSurface(EllipseDirectrix((0, 0, 0), (8, 0, 0), (0, 5, 0), 0.0, 2 * math.pi), (0, 0, 8))
    turn = 2 * math.pi / 12

    def place(t, z, off=0.0):
        way = np.array((5 * math.cos(t), 8 * math.sin(t))) / math.hypot(5 * math.cos(t), 8 * math.sin(t))
        return model.add_point(8 * math.cos(t) + off * way[0], 5 * math.sin(t) + off * way[1], z)

    points = {(i, j): place(i * turn, 4 * j) for i in range(8) for j in range(3)}
    rims = {(i, j): model.add_curve(points[i, j], points[i + 1, j], EllipticArc(
        (0.0, 0.0, 4.0 * j), (8.0, 0.0, 0.0), (0.0, 5.0, 0.0), i * turn, turn)) for i in range(7) for j in range(3)}
    sides = {(i, j): model.add_line(points[i, j], points[i, j + 1]) for i in range(8) for j in range(2)}
    for i in range(7):
        for j in range(2):
            model.add_face([rims[i, j], sides[i + 1, j], rims[i, j + 1], sides[i, j]], surface=hull)
            beams.append(model.add_line(place((i + .5) * turn, 4 * j + .2, 4e-4), place((i + .5) * turn, 4 * j + 3.8, 4e-4)))
    asked, real = [], module._Plate.distance
    monkeypatch.setattr(module._Plate, "distance", lambda self, positions: asked.append(len(positions)) or real(self, positions))
    found = beam_end_gaps(model, beams)
    assert len(found) == 28 and all(item.gap == pytest.approx(4e-4, abs=1e-8) for item in found)
    assert sum(asked) <= 2 * len(found)                                             # 14 panels x 28 ends without it


def test_a_beam_beside_the_rim_of_a_slanted_extruded_wall():
    """Its end is 0.64 mm from the rim; the projection onto the wall says 1.3 mm."""
    model = GeometryModel()

    def place(turn, up):
        return model.add_point(5 * math.cos(turn) + 6 * up, 5 * math.sin(turn), 3 * up)

    a, b, c, d = place(0, 0), place(1, 0), place(1, 1), place(0, 1)
    face = model.add_face([model.add_arc(a, place(.5, 0), b), model.add_line(b, c), model.add_arc(c, place(.5, 1), d), model.add_line(d, a)],
                          surface=ExtrudedSurface(EllipseDirectrix((0, 0, 0), (5, 0, 0), (0, 5, 0), 0.0, 1.0), (6, 0, 3)))
    beam = model.add_line(model.add_point(11.0005, 0, 2.9996), model.add_point(13, 0, 2.9996))
    found, = beam_end_gaps(model, [beam])
    assert (found.face, found.edges) == (face, (beam,)) and found.gap == pytest.approx(math.hypot(5e-4, 4e-4), abs=1e-9)


@pytest.mark.parametrize("fails", [False, True])
def test_the_mesh_session_keeps_the_warning_in_its_record(fails, monkeypatch):
    """Also where the check itself fails: the mesh is there, and the record says why."""
    made, edge = project(4e-4)
    if fails:
        monkeypatch.setitem(sys.modules, "anygeometry.flat_plates", None)
    session = made.mesh_session()
    try:
        assert session.generate_mesh(MeshSettings(target_size=.5)).num_elements
        summary = made.mesh_records[session.mesh_record_id].summary
    finally:
        session.close()
    assert ("were not checked" if fails else f"edge {edge}") in summary["beam_end_warning"] and len(summary["beam_end_gaps"]) == 1


def test_a_failed_check_keeps_the_mesh_and_says_so(monkeypatch):
    """Such as with an ANYgeometry without the module that measures; what stops the job still stops it."""
    made, _edge = project(4e-4)
    monkeypatch.setitem(sys.modules, "anygeometry.flat_plates", None)
    found = checked_beam_end_gaps(made)
    text = beam_end_warning(found)
    assert text.startswith("Beam ends near plates were not checked: ") and "flat_plates" in text
    assert beam_end_summary(found) == {"beam_end_warning": text, "beam_end_gaps": [found[0].text]}

    class Stopped(Exception):
        pass

    def stop():
        raise Stopped

    with pytest.raises(Stopped):
        checked_beam_end_gaps(made, check=stop)


def test_a_triangle_drawn_from_its_lines_is_measured():
    model = GeometryModel()
    model.add_face(model.add_polyline(model.add_points([(0, 0, 0), (4, 0, 0), (1, 2, 0)]), close=True))
    posts = [model.add_line(model.add_point(x, y, z), model.add_point(x, y, 2)) for x, y, z in ((1.25, .5, 0), (3, 1.8, 0), (1.25, .5, 4e-4))]
    (item,) = beam_end_gaps(model, posts)
    assert item.edges == (posts[2],) and item.gap == pytest.approx(4e-4)


def test_the_message_names_ten_points_also_where_one_has_two_entries():
    wall = [(1 - 6e-4, 0, -1), (1 - 6e-4, 10, -1), (1 - 6e-4, 10, 2), (1 - 6e-4, 0, 2)]
    posts = [((2 + k / 2, 2, 4e-4), (2 + k / 2, 2, 3)) for k in range(ENDS_NAMED)]
    model, edges, _faces = deck(((1, 5, 4e-4), (0, 5, 1)), ((1, 5, 4e-4), (3, 5, -1)), *posts, extra=[wall])
    text = beam_end_warning(beam_end_gaps(model, edges))
    assert text.startswith(f"{ENDS_NAMED + 2} beam end(s) ") and text.count("end at point") == ENDS_NAMED + 1 and text.endswith("; and 1 more")


def test_the_message_names_a_few_and_counts_the_others():
    count = ENDS_NAMED + 3
    model, edges, _faces = deck(*(((.5 + .5 * k, 5, 2.5e-4), (.5 + .5 * k, 5, 3)) for k in range(count)))
    text = beam_end_warning(beam_end_gaps(model, edges))
    assert text.startswith(f"{count} beam end(s) stop less than 1 mm from a plate") and text.endswith("; and 3 more")
    assert text.count("0.25 mm from face 1") == ENDS_NAMED and f"beam on edge {edges[0]}, end at point " in text


def project(gap):
    made = Project()
    made.add_material(steel("S355", .01))
    made.add_plate_section("plate", .01, "S355")
    made.add_beam_section(BeamSection("beam", "T-bar", "S355", web_height=.2, web_thickness=.008, flange_width=.1,
                                      flange_thickness=.01))
    g = made.geometry
    made.assign_plate(g.add_plate(g.add_points([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)])), "plate")
    edge = g.add_line(g.add_point(1, 1, gap), g.add_point(1, 1, 2))
    commands.CommandStack(made).run(commands.AddBeamMember([edge], "beam", "Post"))
    return made, edge


def test_a_beam_that_is_split_before_it_gets_its_section_goes_on():
    """Each half then has a member of its own, but no end at the split; a member made by hand ends where it ends."""
    made, _edge = project(1.0)
    g = made.geometry
    a, b, c, d, e, f = g.add_points([(x, y, 4e-4) for y in (.5, 1.5) for x in (.25, 1, 1.75)])
    halves = [g.add_line(a, b), g.add_line(b, c)]
    for half in halves:
        made.assign_beam(half, "beam")
    assert len({member for half in halves for member in g.members_using_edge(half)}) == 2
    assert {item.point for item in project_beam_end_gaps(made)} == {a, c}
    commands.CommandStack(made).run(commands.SplitEdge(halves[0], .5))
    made.generate_mesh(.5)                                       # which gives the new lines their section
    assert {item.point for item in project_beam_end_gaps(made)} == {a, c}
    for name, ends in (("One", (d, e)), ("Two", (e, f))):
        commands.CommandStack(made).run(commands.AddBeamMember([g.add_line(*ends)], "beam", name))
    assert {item.point for item in project_beam_end_gaps(made)} == {a, c, d, e, f}


def test_lines_that_were_drawn_apart_are_one_beam_where_they_meet():
    """Two points in one place are one node of the mesh; a beam onto the plate, or a connection, counts for both."""
    made, _edge = project(1.0)
    g = made.geometry
    a, b, again, c = g.add_points([(.25, 1, 4e-4), (1, 1, 4e-4), (1, 1, 4e-4), (1.75, 1, 4e-4)])
    assert b != again
    for line in (g.add_line(a, b), g.add_line(c, again)):
        made.assign_beam(line, "beam")
    assert {item.point for item in project_beam_end_gaps(made)} == {a, c}
    # A beam that comes onto the plate 30 mm further on in its second line.
    parts = g.add_line(*g.add_points([(.5, .5, 4e-4), (.52, .5, 2.4e-4)])), g.add_line(*g.add_points([(.52, .5, 2.4e-4), (.8, .5, -2e-3)]))
    assert beam_end_gaps(g, parts) == ()
    # The point named is that of the beam, not of another one that starts in the same place and is on the plate.
    p, q = g.add_points([(1.5, .5, 4e-4), (1.5, .5, 4e-4)])
    meets, clear = g.add_line(p, g.add_point(1.75, .5, -.01)), g.add_line(g.add_point(1.5, .8, .5), q)
    assert [(item.edges, item.point) for item in beam_end_gaps(g, [meets, clear])] == [((clear,), q)]
    # Each loose beam with its own point.
    other = g.add_line(p, g.add_point(1.5, .2, .5))
    assert [(item.edges, item.point) for item in beam_end_gaps(g, [other, clear])] == [((clear,), q), ((other,), p)]
    # A connection to the point of one line holds the other too.
    made, _edge = project(1.0)
    g = made.geometry
    first, second = g.add_points([(1, 1, 4e-4), (1, 1, 4e-4)])
    for foot, head in ((first, (1, 1, 1)), (second, (1, 1.5, 1))):
        made.assign_beam(g.add_line(foot, g.add_point(*head)), "beam")
    assert len(project_beam_end_gaps(made)) == 2
    for name, target in (("side", next(iter(g.faces[1].loop)).edge), ("foot", None)):
        commands.CommandStack(made).run(commands.AddConnection(refs=(made.edge(target) if target else commands.EntityRef("vertex", second),), name=name))
        assert len(project_beam_end_gaps(made)) == (2 if target else 0)


@pytest.mark.parametrize("before", [True, False])
def test_a_split_for_the_mesh_changes_nothing_at_another_joint(before):
    """50 mm from a joint with a bend of 20 mrad, before or after the lines got their sections."""
    made, _edge = project(1.0)
    g, stack = made.geometry, commands.CommandStack(made)
    joint = g.add_point(1, 1, 4e-4)
    left, right = (g.add_line(joint, g.add_point(x, 1, 79e-4)) for x in (.25, 1.75))
    lines = [left, right]
    if before:
        stack.run(commands.SplitEdge(left, 1 / 15))
        lines = [right, *(edge for edge in g.edges if edge > right)]
    for line in lines:
        made.assign_beam(line, "beam")
    if not before:
        stack.run(commands.SplitEdge(left, 1 / 15))
    made.generate_mesh(.5)
    found = project_beam_end_gaps(made)
    assert {item.point for item in found} == {joint} and sum(len(item.edges) for item in found) == 2


def test_another_member_beyond_changes_nothing_at_a_joint():
    """A member made by hand is a beam of its own, also where it goes on straight."""
    made, _edge = project(1.0)
    g = made.geometry
    joint, left, right, far = g.add_points([(1, 1, 4e-4), (.8, 1, 16e-4), (1.2, 1, 16e-4), (.1, 1, 58e-4)])
    for end in (left, right):
        made.assign_beam(g.add_line(joint, end), "beam")
    before = project_beam_end_gaps(made)
    assert {item.point for item in before} == {joint}
    commands.CommandStack(made).run(commands.AddBeamMember([g.add_line(left, far)], "beam", "Girder"))
    assert project_beam_end_gaps(made) == before


def test_a_divided_girder_with_branches():
    model = GeometryModel()
    model.add_plate(model.add_points([(-1, -1, 0), (51, -1, 0), (51, 1, 0), (-1, 1, 0)]))
    points = model.add_points([(.25 * k, 0, 4e-4) for k in range(201)])
    lines = [model.add_line(*pair) for pair in zip(points, points[1:])]
    branches = [model.add_line(point, model.add_point(.25 * (k + 1), .6, .02)) for k, point in enumerate(points[1:-1])]
    assert {edge for item in beam_end_gaps(model, lines + branches) for edge in item.edges} == {*branches, lines[0], lines[-1]}


def test_a_line_goes_on_in_one_other_only():
    """A stiffener that rises slowly from a point where a girder was split does not go on in the girder."""
    made, _edge = project(1.0)
    g = made.geometry
    a, b = g.add_points([(.05, 1, 4e-4), (1.95, 1, 4e-4)])
    girder = g.add_line(a, b)
    made.assign_beam(girder, "beam")
    split = commands.CommandStack(made).run(commands.SplitEdge(girder, .05 / 1.9))
    rising = g.add_line(split, g.add_point(.6, 1, .0124))
    made.assign_beam(rising, "beam")
    made.generate_mesh(.5)
    assert {(item.edges, item.point) for item in project_beam_end_gaps(made) if item.point == split} == {((rising,), split)}
    # The same where the girder is two lines that got their sections one by one.
    model = GeometryModel()
    model.add_plate(model.add_points([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)]))
    a, joint, b = model.add_points([(.05, 1, 4e-4), (.1, 1, 4e-4), (1.95, 1, 4e-4)])
    lines = [model.add_line(joint, model.add_point(.6, 1, .0124)), model.add_line(a, joint), model.add_line(joint, b)]
    assert [item.edges for item in beam_end_gaps(model, lines) if item.point == joint] == [(lines[0],)]


def test_the_straightest_line_goes_on():
    """A branch at 0.05 mrad does not take the place of the piece that goes straight on, whichever was drawn first."""
    for first in (0, 1):
        model = GeometryModel()
        model.add_plate(model.add_points([(-20, -1, 0), (20, -1, 0), (20, 1, 0), (-20, 1, 0)]))
        joint = model.add_point(0, 0, 4e-4)
        girder = model.add_line(joint, model.add_point(-10, 0, 4e-4))
        ends = ((.25, 0, 4e-4), (10, 5e-4, 4e-4))
        drawn = {end: model.add_line(joint, model.add_point(*end)) for end in (ends[first], ends[1 - first])}
        loose = {edge for item in beam_end_gaps(model, [girder, *drawn.values()]) if item.point == joint for edge in item.edges}
        assert loose == {drawn[ends[1]]}


@pytest.mark.parametrize("length, rise, bent", [(10, .025, True), (10, .0, False), (10, .0005, False), (.1, .001, True), (.1, .02, True), (1, .01, True)])
def test_lines_go_on_only_where_they_are_straight(length, rise, bent):
    """Whatever their length: a slight bend between two long girders is one."""
    model = GeometryModel()
    model.add_plate(model.add_points([(-20, -1, 0), (20, -1, 0), (20, 1, 0), (-20, 1, 0)]))
    a, b, c = model.add_points([(-length, 0, 4e-4), (0, 0, 4e-4), (length, 0, 4e-4 + rise)])
    lines = [model.add_line(a, b), model.add_line(b, c)]
    assert (b in {item.point for item in beam_end_gaps(model, lines)}) == bent


def test_a_beam_that_is_split_and_bent_after_it_got_its_section_goes_on():
    """Its lines are one member, straight or not."""
    made, _edge = project(1.0)
    g = made.geometry
    a, b = g.add_points([(.25, 1, 4e-4), (1.75, 1, 4e-4)])
    line = g.add_line(a, b)
    made.assign_beam(line, "beam")
    stack = commands.CommandStack(made)
    middle = stack.run(commands.SplitEdge(line, .5))
    stack.run(commands.MoveEntities([commands.EntityRef("vertex", middle)], (0, .2, 0)))
    assert tuple(made.geometry.vertex_position(middle)) == (1, 1.2, 4e-4)
    made.generate_mesh(.5)
    assert {item.point for item in project_beam_end_gaps(made)} == {a, b}


def test_a_beam_well_inside_a_cone_with_one_rim_is_not_near_it():
    """Its distance is not known there, but that of the whole cone is."""
    from anygeometry.surfaces import Cone
    model = GeometryModel()
    ring = model.add_points([(math.cos(k * math.pi / 2), math.sin(k * math.pi / 2), 0) for k in range(4)])
    model.add_face([model.add_arc(ring[k], model.add_point(math.cos((k + .5) * math.pi / 2), math.sin((k + .5) * math.pi / 2), 0), ring[(k + 1) % 4])
                    for k in range(4)], surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 2.0))
    inside = model.add_line(*model.add_points([(.12, .02, .7), (.12, .02, 1.1)]))
    assert beam_end_gaps(model, [inside]) == ()
    close = model.add_line(*model.add_points([(.5 + 4e-4, 0, 1.0), (.2, 0, 1.0)]))
    found = beam_end_gaps(model, [close])
    assert len(found) == 1 and found[0].gap is None
    bracket = model.add_plate(model.add_points([(.5002, -.2, 1.0007), (.9, -.2, 1.0007), (.9, .2, 1.0007), (.5002, .2, 1.0007)]))
    both = beam_end_gaps(model, [model.add_line(*model.add_points([(.5 + 4e-4, 0, 1.0), (1.2, 0, 1.0)]))])
    assert {(item.face, None if item.gap is None else round(item.gap, 7)) for item in both} == {(found[0].face, None), (bracket, 7e-4)}


def test_every_plate_that_cannot_be_measured_is_named():
    """Any of them can be the nearest: an end between two cones that almost touch."""
    from anygeometry.surfaces import Cone
    model, faces = GeometryModel(), []
    for x in (0.0, 2.0008):
        ring = model.add_points([(x + math.cos(k * math.pi / 2), math.sin(k * math.pi / 2), 0) for k in range(4)])
        faces.append(model.add_face([model.add_arc(ring[k], model.add_point(x + math.cos((k + .5) * math.pi / 2), math.sin((k + .5) * math.pi / 2), 0),
                                                   ring[(k + 1) % 4]) for k in range(4)], surface=Cone((x, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 2.0)))
    line = model.add_line(*model.add_points([(1.00065, 0, 2e-4), (1.00065, .8, 2e-4)]))
    assert {(item.face, item.gap) for item in beam_end_gaps(model, [line])} == {(face, None) for face in faces}
    assert beam_end_warning(beam_end_gaps(model, [line])).startswith("1 beam end(s) are near a plate whose distance")


@pytest.mark.parametrize("axis", [(0, 0, 1), (1, 1, 1), (-2, 1, -.5)])
@pytest.mark.parametrize("size, height", [(1, 2), (1, 40), (20, 2), (20, 40)])
def test_an_end_beyond_the_rim_or_the_tip_of_a_cone(size, height, axis):
    """The plate ends at the rim, the surface goes on below it: each end against the distance from the line of the cone."""
    from anygeometry.surfaces import Cone
    rng = np.random.default_rng(3)
    model = GeometryModel()
    axis = np.array(axis) / np.linalg.norm(axis)
    first = np.cross(axis, (0, 1, 0)) / np.linalg.norm(np.cross(axis, (0, 1, 0)))
    turned = np.column_stack([first, np.cross(axis, first), axis])
    at = lambda k: turned @ (size * math.cos(k * math.pi / 2), size * math.sin(k * math.pi / 2), 0)
    ring = model.add_points([at(k) for k in range(4)])
    model.add_face([model.add_arc(ring[k], model.add_point(*at(k + .5)), ring[(k + 1) % 4]) for k in range(4)],
                   surface=Cone(-.15 * height * axis, axis, first, 1.15 * size, 0.0, 1.15 * height))
    slant = np.array([-size, height]) / math.hypot(size, height)
    seen = set()
    for k, off in enumerate(rng.uniform(-3e-3, 3e-3, (60, 2))):
        corner = np.array([(size, 0.0), (size / 2, height / 2), (0.0, height)][k % 3])
        place = np.abs(corner + off) if k % 3 == 2 else corner + off
        along = float(np.clip((place - (size, 0.0)) @ slant, 0.0, math.hypot(size, height)))
        gap = float(np.linalg.norm(place - (size, 0.0) - along * slant))
        if abs(gap - 1e-3) < 1e-6 or gap < 1e-6:
            continue
        turn = rng.uniform(0, 2 * math.pi)
        end = (place[0] * math.cos(turn), place[0] * math.sin(turn), place[1])
        if k % 6 == 2:                                          # on the axis
            end, gap = (0, 0, place[1]), (place[1] - height) * (1 if place[1] > height else size / math.hypot(size, height))
            place, gap = np.array([0, place[1]]), abs(gap)
            if abs(gap - 1e-3) < 1e-6:
                continue
        line = model.add_line(model.add_point(*turned @ end), model.add_point(*turned @ (end[0], end[1], height + 5)))
        found = beam_end_gaps(model, [line])
        listed = bool([item for item in found if item.point == model.edges[line].start])
        inside = 0 < place[1] < height and place[0] / size + place[1] / height < 1
        met = not listed and gap < 1e-3 and inside              # from there the beam goes up through the cone, and is joined to it
        assert met or listed == (gap < 1e-3), (k, gap)
        seen.add(listed)
    assert seen == {True, False}


@pytest.mark.parametrize("turn", [.3, .785, 1.2, 2.0, 2.4, 3.9, 5.5])
def test_only_the_plate_of_a_cone_at_the_end_is_named(turn):
    """A cone to its tip, of plates, open from 4.7 to 2 pi: the distance is not always known, but at which plate the end is."""
    from anygeometry.surfaces import Cone
    model = GeometryModel()
    cone, tip = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 2.0), model.add_point(0, 0, 2)
    at = lambda angle, radius=1.0, z=0.0: (radius * math.cos(angle), radius * math.sin(angle), z)
    turns = (0.0, 1.0, math.pi / 2, math.pi, 1.5 * math.pi)
    rim = model.add_points([at(angle) for angle in turns])
    slopes = [model.add_line(point, tip) for point in rim]
    faces = [model.add_face([model.add_arc(rim[k], model.add_point(*at((turns[k] + turns[k + 1]) / 2)), rim[k + 1]), slopes[k + 1], slopes[k]],
                            surface=cone) for k in range(4)]
    line = model.add_line(model.add_point(*at(turn, .5004, 1)), model.add_point(*at(turn, 1.2, 1)))
    found = beam_end_gaps(model, [line])
    assert [item.face for item in found] == [face for face, low, high in zip(faces, turns, turns[1:]) if low < turn < high]
    assert all(item.gap is None or abs(item.gap - 4e-4 * 2 / math.sqrt(5)) < 1e-9 for item in found)


def test_each_beam_of_a_joint_is_named_with_its_line():
    from anyfem.beam_end_gaps import beam_end_lines, beam_end_summary
    made, _edge = project(1.0)
    g, stack = made.geometry, commands.CommandStack(made)
    foot = g.add_point(1, 1, 4e-4)
    lines = [g.add_line(foot, g.add_point(x, 1, 1)) for x in (.5, 1.5)]
    for line, name in zip(lines, ("Z brace", "A brace")):
        stack.run(commands.AddBeamMember([line], "beam", name))
    found = project_beam_end_gaps(made)
    assert f"beam 'Z brace' on edge {lines[0]}, beam 'A brace' on edge {lines[1]}, end at point {foot}" in found[0].text and len(found) == 1
    assert beam_end_lines(beam_end_summary(found)) == ["warning: " + beam_end_warning(found)] and beam_end_lines({}) == []


def test_the_warning_is_wrapped_to_the_width_of_the_tk_panel():
    tk = pytest.importorskip("tkinter")
    from anyfem.ui.panels import _pack_wrapped
    from anyfem.ui.workspace import DetailsWorkspace
    made, _edge = project(4e-4)
    found = project_beam_end_gaps(made)
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        root.geometry("350x600-3000-3000")
        for size, high in ((9, 50), (14, 50), (14, 900)):                                  # also larger letters, and a panel that scrolls
            details = DetailsWorkspace(root)
            details.pack(fill="both", expand=True)
            panel = tk.Frame(details._content)
            tk.Frame(panel, height=high).pack()
            label = tk.Label(panel, text="no mesh", font=("TkDefaultFont", size), justify="left")
            _pack_wrapped(label)
            details.add(panel, text="Mesh")
            root.update()
            canvas = details._canvas
            assert details._content.winfo_height() == max(canvas.winfo_height(), details._content.winfo_reqheight())
            label.configure(text=beam_end_warning(found) * 12)                             # as after meshing
            for _ in range(4):
                root.update()
            assert 300 < label.winfo_width() <= 350 and label.winfo_reqwidth() <= 350
            assert label.winfo_height() >= label.winfo_reqheight() > 100
            bottom = label.winfo_rooty() + label.winfo_height() - details._content.winfo_rooty()
            assert bottom <= float(str(canvas.cget("scrollregion")).split()[3])
            canvas.yview_moveto(1.0)
            root.update()
            label.configure(text="no mesh")                                                # and after the next one, without an end
            for _ in range(4):
                root.update()
            assert details._content.winfo_ismapped() and label.winfo_viewable()
            assert float(str(canvas.cget("scrollregion")).split()[3]) == max(canvas.winfo_height(), details._content.winfo_reqheight())
            assert canvas.canvasy(canvas.winfo_height()) <= details._content.winfo_reqheight()
            details.destroy()
    finally:
        root.destroy()


@pytest.mark.parametrize("curved", [False, True])
def test_a_post_on_a_line_that_a_connection_holds_is_tied(curved):
    """The mesh has a node of the line there, and the connection holds all of them."""
    made, _edge = project(1.0)
    g, stack = made.geometry, commands.CommandStack(made)
    a, b = g.add_points([(.25, 1, 4e-4), (1.75, 1, 4e-4)])
    girder = g.add_arc(a, g.add_point(1, 1.3, 4e-4), b) if curved else g.add_line(a, b)
    foot = g.add_point(1, 1.3 if curved else 1, 4e-4) if not curved else g.add_point(*g.sample_edge(girder, np.array([.4]))[0])
    post = g.add_line(foot, g.add_point(1, 1, 1))
    for line in (girder, post):
        made.assign_beam(line, "beam")
    assert {item.point for item in project_beam_end_gaps(made)} == {a, b, foot}
    stack.run(commands.AddConnection(refs=(made.edge(next(iter(g.faces[1].loop)).edge),), name="side"))
    assert {item.point for item in project_beam_end_gaps(made)} == {a, b, foot}
    stack.run(commands.AddConnection(refs=(made.edge(girder),), name="girder"))
    assert project_beam_end_gaps(made) == ()


def test_only_curves_that_a_connection_holds_are_measured(monkeypatch):
    """Frames with a bowed edge and a stub 0.4 mm off each, and one connection, to a straight edge of the last."""
    made, _edge = project(1.0)
    g = made.geometry
    for x in range(3, 13):
        a, b, c, d = g.add_points([(x, 0, 0), (x, 2, 0), (x, 2, 1), (x, 0, 1)])
        last = g.add_line(c, d)
        made.assign_plate(g.add_face([g.add_arc(a, g.add_point(x, 1, -.2), b), g.add_line(b, c), last, g.add_line(d, a)]), "plate")
        made.assign_beam(g.add_line(*g.add_points([(x + 4e-4, 1, .5), (x + .5, 1, .5)])), "beam")
    asked, real = [], GeometryModel.closest_edge_point
    monkeypatch.setattr(GeometryModel, "closest_edge_point", lambda self, edge, place: asked.append(edge) or real(self, edge, place))
    without, before = len(project_beam_end_gaps(made)), len(asked)
    commands.CommandStack(made).run(commands.AddConnection(refs=(made.edge(last),), name="last"))
    del asked[:]
    assert len(project_beam_end_gaps(made)) == without == 10 and len(asked) == before


def test_a_beam_without_a_name_has_the_one_of_the_tree():
    made, _edge = project(1.0)
    g = made.geometry
    line = g.add_line(g.add_point(1, 1.5, 4e-4), g.add_point(1, 1.5, 1))
    commands.CommandStack(made).run(commands.AddBeamMember([line], "beam"))
    member, = g.members_using_edge(line)
    assert not g.members[member].name
    assert f"beam 'Beam {member}' on edge {line}, " in beam_end_warning(project_beam_end_gaps(made))


def test_an_end_that_a_connection_names_is_tied_already():
    made, edge = project(4e-4)
    assert len(project_beam_end_gaps(made)) == 1
    side = next(iter(made.geometry.faces[1].loop)).edge
    stack = commands.CommandStack(made)
    stack.run(commands.AddConnection(refs=(made.edge(side),), name="other"))
    assert len(project_beam_end_gaps(made)) == 1
    stack.run(commands.AddConnection(refs=(made.edge(edge), ), name="post"))
    assert project_beam_end_gaps(made) == ()


@pytest.mark.parametrize("gap", [0.0, 4e-4])
def test_connections_cost_nothing_without_an_end_near_them(gap, monkeypatch):
    """They are only asked about the points with such an end, and without one not at all."""
    made, _edge = project(gap)
    stack, asked, real = commands.CommandStack(made), [], type(made.regions).resolve
    for number in range(5):
        stack.run(commands.AddConnection(refs=(commands.EntityRef("vertex", made.geometry.add_point(5, number, 0)),), name=f"far {number}"))
    monkeypatch.setattr(type(made.regions), "resolve", lambda self, region, **given: asked.append(len(given["candidates"])) or real(self, region, **given))
    assert len(project_beam_end_gaps(made)) == bool(gap)
    assert asked == ([1] * 5 if gap else [])


@pytest.mark.parametrize("route", ["at once", "job", "Qt"])
def test_the_warning_is_in_the_mesh_record_the_message_and_the_panel(route):
    from test_mesh_publication_lifecycle import FileWorkbench
    if route == "Qt":
        if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
            pytest.skip("enable real Qt widget tests with ANYFEM_RUN_QT_TESTS=1")
        pytest.importorskip("PySide6")
        from PySide6.QtWidgets import QApplication
        _gui = QApplication.instance() or QApplication([])
    for gap in (0., 4e-4):
        app = FileWorkbench(project(gap)[0], mesh_task_manager_factory=lambda: MeshTaskManager(executor="thread"))
        try:
            if route == "job":
                app.generate_mesh_async(.5)
                stop = time.monotonic() + 90
                while app.mesh_task_manager.busy and time.monotonic() < stop:
                    app._poll_mesh_jobs()
                    time.sleep(.02)
            else:
                app.generate_mesh(.5)
            record = app.project.mesh_records[app.mesh_record_id]
            assert record.status == "completed", record.diagnostics
            warning = record.summary.get("beam_end_warning")
            assert ("beam_end_warning" in record.summary) == ("beam_end_gaps" in record.summary) == bool(gap)
            assert "'Post'" in warning and "0.4 mm from face 1" in warning if gap else warning is None
            assert ("ready to solve; warning: 1 beam end(s) stop" in app.status) == bool(gap) and app.status.startswith("Mesh created")
            if route == "Qt":
                from html import escape
                from PySide6.QtCore import Qt
                from anyfem.ui.qt.tasks import MeshTask
                task = MeshTask(app)
                task.refresh()
                assert (warning in task.summary.text()) if gap else "beam end" not in task.summary.text()
                assert task.summary.toolTip() == ("<qt>" + "<br>".join(map(escape, record.summary["beam_end_gaps"])) if gap else "")
                assert task.summary.textFormat() == Qt.PlainText                        # as in "Post <B>"
                assert "\n".join(record.summary.get("beam_end_gaps", ())) in app.mesh_diagnostic_report()
                mesh, app.mesh = app.mesh, None
                later = replace(record, id="later", summary={"status": "cancelled"})
                app.project.mesh_records["later"] = later
                app._mesh_details_record_id = "later"                                   # and the model was changed: nothing to show
                task.refresh()
                assert task.summary.text() == "No active mesh"
                app._inspection_mesh = mesh                                              # a mesh kept for inspection
                task.refresh()
                assert (warning or "No active mesh") in task.summary.text()
                assert "\n".join(record.summary.get("beam_end_gaps", ())) in app.mesh_diagnostic_report()
                app._inspection_mesh, app.mesh = None, mesh                             # the active one again, after the cancelled job
                task.refresh()
                assert "\n".join(record.summary.get("beam_end_gaps", ())) in app.mesh_diagnostic_report()
                app.mesh = None
                task.refresh()
                assert task.summary.toolTip() == ""
        finally:
            app.mesh_task_manager.shutdown()


def test_automation_gives_the_warning():
    from anyfem.automation.session import FemSession
    from anyfem.document import DocumentSession

    for gap in (0., 4e-4):
        session = FemSession({"resolve_read": str, "resolve_write": str}, executor="thread")
        try:
            session.document = DocumentSession(project(gap)[0])
            answer = session.call("mesh", {"target_size": .5, "wait_s": 60})
            assert answer["status"] == "completed", answer
            given = {key: value for key, value in answer["mesh"].items() if key.startswith("beam_end")}
            assert set(given) == ({"beam_end_warning", "beam_end_gaps"} if gap else set())
            assert all("0.4 mm from face 1" in str(value) for value in given.values())
        finally:
            session.close()


@pytest.mark.parametrize("executor", ["thread", "process"])
def test_a_mesh_job_brings_the_list(executor):
    from anyfem.document import DocumentSession

    for gap in (0., 4e-4):
        made, edge = project(gap)
        manager = MeshTaskManager(executor=executor)
        try:
            manager.submit("job", DocumentSession(made).snapshot(), MeshSettings.create(.5, element_order="linear"))
            stop, event = time.monotonic() + 100, None
            while time.monotonic() < stop and (event is None or event.kind not in ("completed", "failed")):
                event = next(iter([item for item in manager.poll() if item.kind in ("completed", "failed")]), event)
                time.sleep(.02)
        finally:
            manager.shutdown()
        assert event.kind == "completed", event.message
        result = event.payload
        assert tuple(made.geometry.vertex_position(made.geometry.edges[edge].start)) == (1, 1, gap)
        if not gap:
            assert result.beam_end_gaps == ()
            continue
        (item,) = result.beam_end_gaps
        assert (item.edges, item.names, item.face) == ((edge,), ("Post",), 1) and item.gap == pytest.approx(gap)
        assert "beam 'Post' on edge" in beam_end_warning(result.beam_end_gaps)
        nodes = np.array(list(result.mesh.nodes.values()))
        assert np.sum(np.all(np.abs(nodes - (1, 1, gap)) < 1e-12, axis=1)) == 1       # the post still ends there


def test_the_mesh_is_the_same_without_the_check(monkeypatch):
    from anyfem import mesh_jobs
    from anyfem.document import DocumentSession
    from anymesher.serialize import mesh_to_dict

    snapshot, results = DocumentSession(project(4e-4)[0]).snapshot(), []
    for _ in range(2):
        manager = MeshTaskManager(executor="thread")
        try:
            manager.submit("job", snapshot, MeshSettings.create(.5, element_order="linear"))
            stop, events = time.monotonic() + 100, []
            while time.monotonic() < stop and not any(item.kind in ("completed", "failed") for item in events):
                events.extend(manager.poll())
                time.sleep(.02)
        finally:
            manager.shutdown()
        results.append(events[-1].payload)
        monkeypatch.setattr(mesh_jobs, "checked_beam_end_gaps", lambda *_args, **_options: ())
    first, second = results
    assert len(first.beam_end_gaps) == 1 and second.beam_end_gaps == ()
    assert first.mesh_hash == second.mesh_hash and first.mesh_input_hash == second.mesh_input_hash
    # As delivered: nodes, elements and what belongs to them; the two left out have a new name and the times of each run.
    whole = [{key: repr(value) for key, value in mesh_to_dict(result.mesh).items() if key not in ("structural_preparation", "hybrid_diagnostics")}
             for result in results]
    assert first.mesh.hybrid_diagnostics.get("automation", {}).get("status") == second.mesh.hybrid_diagnostics.get("automation", {}).get("status")
    assert whole[0] == whole[1] and {"nodes", "quads", "beams", "elements_of_member"} <= set(whole[0]) and whole[0]["beams"] != "[]"


def test_every_end_is_in_the_summary_also_those_that_the_message_only_counts():
    from anyfem.beam_end_gaps import beam_end_summary
    model, edges, _faces = deck(*(((.5 + .5 * k, 5, 2.5e-4), (.5 + .5 * k, 5, 3)) for k in range(ENDS_NAMED + 1)))
    summary = beam_end_summary(beam_end_gaps(model, edges))
    assert summary["beam_end_warning"].endswith("; and 1 more") and len(summary["beam_end_gaps"]) == ENDS_NAMED + 1
    assert f"beam on edge {edges[-1]}, " in summary["beam_end_gaps"][-1] and beam_end_summary(()) == {}


def test_a_connection_that_cannot_be_read_does_not_stop_the_check(monkeypatch):
    made, edge = project(4e-4)
    commands.CommandStack(made).run(commands.AddConnection(refs=(made.edge(edge),), name="post"))

    asked = []

    def broken(self, connection, *, among=None):
        asked.append(connection)
        raise TypeError("a text and a number")
    monkeypatch.setattr(Project, "connection_targets", broken)
    assert len(project_beam_end_gaps(made)) == 1 and len(asked) == 1


def meshed(made, size=.25):
    """The result of a mesh job of a project."""
    from anyfem.document import DocumentSession

    manager = MeshTaskManager(executor="thread")
    try:
        manager.submit("job", DocumentSession(made).snapshot(), MeshSettings.create(size, element_order="linear"))
        stop, event = time.monotonic() + 100, None
        while time.monotonic() < stop and event is None:
            event = next(iter([item for item in manager.poll() if item.kind in ("completed", "failed")]), None)
            time.sleep(.02)
    finally:
        manager.shutdown()
    assert event is not None and event.kind == "completed", event and event.message
    return event.payload


def plate_from_a_file(start, *, off, stored=True, section="plate", far=None):
    """A plate whose third corner is ``off`` its own stored plane, as rounded numbers make it, and a beam from a point of its own."""
    made = project(0)[0].__class__()
    made.add_material(steel("S355", .01))
    made.add_plate_section("plate", .01, "S355")
    made.add_beam_section(BeamSection("beam", "T-bar", "S355", web_height=.2, web_thickness=.008, flange_width=.1,
                                      flange_thickness=.01))
    g = made.geometry
    corners = g.add_points([(0., 0., 0.), (1., 0., 0.), (1., 1., off), (0., 1., 0.)])
    face = g.add_face([g.add_line(corners[k], corners[(k + 1) % 4]) for k in range(4)], corners=(0, 1, 2, 3),
                      surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)) if stored else None)
    if section:
        made.assign_plate(face, section)
    edge = g.add_line(g.add_point(*start), g.add_point(*(far or (3., start[1], 0.))))
    commands.CommandStack(made).run(commands.AddBeamMember([edge], "beam", "Post"))
    return made, edge, face


@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("start", [(1., 0., 0.), (1., .5, 4e-9)])
def test_an_end_on_a_plate_that_the_mesh_does_not_join_is_listed(start, stored):
    """ANYgeometry cannot lay out a plate that is off its own plane, and leaves the end loose; the mesh has two nodes at one place."""
    made, edge, face = plate_from_a_file(start, off=8e-9, stored=stored)
    result = meshed(made)
    point = made.geometry.edges[edge].start
    node = result.mesh.node_of_vertex[point]
    assert not any(node in nodes for nodes in result.mesh.shells.values())
    assert [(item.edges, item.point, item.face, item.joined) for item in result.beam_end_gaps] == [((edge,), point, face, False)]
    warning = beam_end_warning(result.beam_end_gaps)
    assert warning.startswith(f"1 beam end(s) are on a plate but not joined to it in the mesh: beam 'Post' on edge {edge}, ")
    assert warning.endswith(f"on face {face}, not joined") and " mm" not in warning


@pytest.mark.parametrize("start, far", [((1., 0., 0.), None), ((1., .5, 0.), None), ((.4, .5, 0.), (.4, .5, 2.)), ((0., .5, 0.), (1., .5, 0.))])
def test_an_end_that_the_mesh_joins_is_not_listed(start, far):
    made, edge, _face = plate_from_a_file(start, off=0., far=far)
    result = meshed(made)
    node = result.mesh.node_of_vertex[made.geometry.edges[edge].start]
    assert any(node in nodes for nodes in result.mesh.shells.values()) and node in result.mesh.nodes_of_edge[edge]
    assert result.mesh.elements_of_edge[edge] and result.beam_end_gaps == ()


def test_an_unjoined_end_that_a_connection_names_is_not_listed():
    made, edge, _face = plate_from_a_file((1., .5, 4e-9), off=8e-9)
    mesh = meshed(made).mesh
    assert len(project_beam_end_gaps(made, mesh=mesh)) == 1
    point = made.geometry.edges[edge].start
    made.connection_targets = lambda _connection, among: [EntityRef("vertex", point)]
    made.connections.append(object())
    assert project_beam_end_gaps(made, mesh=mesh) == ()


@pytest.mark.parametrize("held, listed", [("plate", 1), ("side", 1), ("beam", 0), ("line", 0)])
def test_a_connection_counts_for_the_node_that_it_holds(held, listed):
    """The corner of the plate and the end of the beam are two nodes at one place; a load on the corner does not join the beam."""
    made, edge, face = plate_from_a_file((1., 0., 0.), off=8e-9)
    g = made.geometry
    side = g.faces[face].loop[0].edge
    ref = {"plate": EntityRef("vertex", g.edges[side].end), "side": EntityRef("edge", side),
           "beam": EntityRef("vertex", g.edges[edge].start), "line": EntityRef("edge", edge)}[held]
    mesh = meshed(made).mesh
    commands.CommandStack(made).run(commands.AddConnection(refs=(ref,), name="held"))
    assert len(project_beam_end_gaps(made, mesh=mesh)) == listed


def test_each_kind_of_warning_names_its_ends():
    gaps = [BeamEndGap((k,), k, (0., 0., 0.), 1, 1e-4) for k in range(ENDS_NAMED + 2)]
    loose = [BeamEndGap((99,), 99, (0., 0., 0.), 1, 0., joined=False)]
    warning = beam_end_warning([*gaps, *loose])
    assert "and 2 more. 1 beam end(s) are on a plate but not joined to it in the mesh: beam on edge 99, " in warning


def beam_mesh(nodes, beams, shells, faces, vertices, couplings=()):
    """What the check reads of a mesh: the places of the nodes, for each line the nodes of its elements, and the plates."""
    elements = [(edge, tuple(item)) for edge, items in beams.items() for item in items]
    return SimpleNamespace(
        nodes={node: np.array(place, float) for node, place in nodes.items()}, shells=dict(shells),
        beams={100 + k: item for k, (_edge, item) in enumerate(elements)}, elements_of_face=faces, node_of_vertex=vertices,
        elements_of_edge={edge: [100 + k for k, (other, _item) in enumerate(elements) if other == edge] for edge in beams},
        nodes_of_edge={edge: sorted({node for item in items for node in item}) for edge, items in beams.items()},
        couplings={k: SimpleNamespace(beam_node=node, plate_nodes=tuple(plate), weights=tuple(weights) or (1 / len(plate),) * len(plate))
                   for k, (node, plate, *weights) in enumerate(couplings)})


def test_what_counts_as_joined_in_a_mesh():
    """By its own node: of two beams at the corner one starts in the corner itself, the other in a point of its own there."""
    made, edge, face = plate_from_a_file((1., 0., 0.), off=8e-9)
    g = made.geometry
    corner, foot = g.edges[g.faces[face].loop[0].edge].end, g.edges[edge].start
    leg = g.add_line(corner, g.add_point(1., 0., 2.))

    def ends(**changes):
        mesh = beam_mesh(**{
            "nodes": {1: (1, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (1.05, 0, 0), 5: (3, 0, 0), 6: (1, 0, 2)},
            "shells": {1: (1, 3)}, "beams": {edge: [(2, 4), (4, 5)], leg: [(1, 6)]}, "faces": {face: [1]},
            "vertices": {corner: 1, foot: 2}, **changes})
        return [item.edges for item in unjoined_beam_ends(g, [edge, leg], mesh)]

    assert ends() == [(edge,)]
    assert ends(beams={edge: [(1, 4), (4, 5)], leg: [(1, 6)]}) == []
    assert ends(couplings=[(2, (1, 3))]) == []
    assert ends(couplings=[(2, (4,))]) == [(edge,)]
    assert ends(couplings=[(2, (4, 1, 3), 0., 1., 0.)]) == []   # a node without weight is not coupled
    assert ends(couplings=[(2, (4, 1), .5, .5)]) == [(edge,)]
    assert ends(shells={1: (1, 3, 4)}) == []                    # the beam is joined 50 mm from its end
    assert ends(shells={1: (1, 3), 2: (4, 3)}) == [(edge,)]     # to another plate there
    assert ends(couplings=[(4, (1,))]) == []
    assert ends(faces={}) == [] == ends(beams={leg: [(1, 6)]})


def test_an_end_that_the_mesh_couples_across_its_gap_is_not_listed():
    made, edge = project(4e-4)
    mesh = meshed(made).mesh
    assert [item.gap for item in project_beam_end_gaps(made, mesh=mesh)] == [pytest.approx(4e-4)]
    node, near = mesh.node_of_vertex[made.geometry.edges[edge].start], next(iter(mesh.shells.values()))
    mesh.couplings[max(mesh.couplings, default=10 ** 6) + 1] = SimpleNamespace(beam_node=node, plate_nodes=tuple(near), weights=(1 / len(near),) * len(near))
    assert project_beam_end_gaps(made, mesh=mesh) == ()


def test_the_way_along_a_bent_beam_counts():
    """The joint is 60 mm from the end in space and about 140 mm along the beam."""
    made, _edge, face = plate_from_a_file((1., 0., 0.), off=8e-9)
    g = made.geometry
    first, bend, last = g.add_point(1., 0., 0.), g.add_point(1.07, .06, 0.), g.add_point(.9, .03, 0.)
    lines = [g.add_line(first, bend), g.add_line(bend, last)]
    g.add_member(lines, name="Bent")
    mesh = beam_mesh({1: (1, 0, 0), 2: (1.07, .06, 0), 3: (1.02, .05, 0), 4: (.9, .03, 0)}, {lines[0]: [(1, 2)], lines[1]: [(2, 3), (3, 4)]},
                     {1: (3,)}, {face: [1]}, {first: 1, bend: 2, last: 4})
    assert (lines[0],) in [item.edges for item in unjoined_beam_ends(g, lines, mesh)]


def test_the_way_is_that_of_the_elements_also_past_a_split():
    """A half circle of 107 mm is one element of 68 mm here; the joint is 2 mm behind it."""
    made, _edge, face = plate_from_a_file((1., 0., 0.), off=8e-9)
    g = made.geometry
    ends = g.add_points([(1., 0., 0.), (1., .034, -.034), (1., .068, 0.), (1., .068, 1.)])
    lines = [g.add_arc(*ends[:3]), g.add_line(ends[2], ends[3])]
    g.add_member(lines, name="Bracket")
    mesh = beam_mesh({1: (1, 0, 0), 2: (1, .068, 0), 3: (1, .068, .002), 4: (1, .068, 1)}, {lines[0]: [(1, 2)], lines[1]: [(2, 3), (3, 4)]},
                     {1: (3,)}, {face: [1]}, {ends[0]: 1, ends[2]: 2, ends[3]: 4})
    assert unjoined_beam_ends(g, lines, mesh) == ()


def test_the_way_along_a_curved_beam_counts():
    """A half circle of 40 mm: the joint is 126 mm along it and 80 mm across."""
    made, _edge, face = plate_from_a_file((1., 0., 0.), off=8e-9)
    g = made.geometry
    places = [(1., .04 - .04 * math.cos(a), -.04 * math.sin(a)) for a in np.linspace(0., math.pi, 9)]
    ends = g.add_points([places[0], places[4], places[8]])
    line = g.add_arc(*ends)
    nodes = {k + 1: place for k, place in enumerate(places)}
    # elements with a node between their ends, in any order and either direction
    mesh = beam_mesh({**nodes, 50: (.5, .5, 0)}, {line: [(5, 6, 7), (3, 2, 1), (3, 4, 5), (9, 8, 7)]}, {1: (9, 50)}, {face: [1]},
                     {ends[0]: 1, ends[2]: 9})
    assert [(item.edges, item.point) for item in unjoined_beam_ends(g, [line], mesh)] == [((line,), ends[0])]


@pytest.mark.parametrize("gap", [0., 4e-4])
@pytest.mark.parametrize("coupled, listed", [((), 1), ((21,), 0), ((22,), 0), ((23,), 1)])
def test_an_eccentric_beam_counts_by_its_own_nodes(coupled, listed, gap):
    """Its elements are 25 mm off the line, on nodes of their own: the tip, 50 mm and 1 m from it. Both kinds of warning."""
    made, _edge, face = plate_from_a_file((1., 0., 0.), off=8e-9)
    g = made.geometry
    foot, top = g.add_point(1., .5, 4e-9 + gap), g.add_point(1., .5, 3.)
    line = g.add_line(foot, top)
    made.assign_beam(line, "beam")
    nodes = {1: (1, .5, gap), 2: (1, .5, 3), 21: (1.025, .5, gap), 22: (1.025, .5, gap + .05), 23: (1.025, .5, 1), 24: (1.025, .5, 3),
             31: (1, 0, 0), 32: (1, 1, 0), 33: (0, 1, 0)}
    mesh = beam_mesh(nodes, {line: [(21, 22), (22, 23), (23, 24)]}, {1: (31, 32, 33)}, {face: [1]}, {foot: 1, top: 2},
                     [(node, (31, 32)) for node in coupled])
    found = [item for item in project_beam_end_gaps(made, mesh=mesh) if item.edges == (line,)]
    assert len(found) == listed and all(item.point == foot and item.joined is (None if gap else False) for item in found)


@pytest.mark.parametrize("gap", [0., 4e-4])
@pytest.mark.parametrize("offset, listed", [(False, 0), (True, 1)])
def test_a_connection_at_the_point_of_an_eccentric_beam_does_not_hold_it(offset, listed, gap):
    """The connection takes the node of the point; the elements of a beam with an eccentricity have others."""
    made, _edge, face = plate_from_a_file((1., 0., 0.), off=8e-9)
    g = made.geometry
    foot, top = g.add_point(1., .5, 4e-9 + gap), g.add_point(1., .5, 3.)
    line = g.add_line(foot, top)
    made.assign_beam(line, "beam")
    commands.CommandStack(made).run(commands.AddConnection(refs=(EntityRef("vertex", foot),), name="held"))
    mesh = beam_mesh({1: (1, .5, gap), 2: (1, .5, 3), 21: (1.025, .5, gap), 22: (1.025, .5, 3), 31: (1, 0, 0), 32: (1, 1, 0), 33: (0, 1, 0)},
                     {line: [(21, 22) if offset else (1, 2)]}, {1: (31, 32, 33)}, {face: [1]}, {foot: 1, top: 2})
    assert len([item for item in project_beam_end_gaps(made, mesh=mesh) if item.edges == (line,)]) == listed


def test_a_joint_to_one_plate_does_not_hide_the_gap_to_the_next():
    """A wall beside the deck; the beam is joined to the deck 50 mm from its end."""
    made, edge = project(4e-4)
    g = made.geometry
    wall = g.add_plate(g.add_points([(1 - 8e-4, 0, 0), (1 - 8e-4, 2, 0), (1 - 8e-4, 2, 1), (1 - 8e-4, 0, 1)]))
    foot, top = g.edges[edge].start, g.edges[edge].end
    deck_face = next(face for face in g.faces if face != wall)
    mesh = beam_mesh({1: (1, 1, 4e-4), 2: (1, 1, .05), 3: (1, 1, 2), 11: (0, 0, 0), 12: (2, 0, 0), 13: (0, 2, 0)}, {edge: [(1, 2), (2, 3)]},
                     {1: (11, 12, 13)}, {deck_face: [1]}, {foot: 1, top: 3}, [(2, (11, 12, 13))])
    assert [item.face for item in project_beam_end_gaps(made)] == [deck_face]
    assert [(item.face, item.gap) for item in project_beam_end_gaps(made, mesh=mesh)] == [(wall, pytest.approx(8e-4))]


def test_couplings_are_read_once_for_all_plates():
    """Many plates with many stiffeners: the couplings are not gone through again for each plate."""
    model, edges, faces = deck(*(((20. * k, 0., 0.), (20. * k, -1., 0.)) for k in range(1, 7)),
                               extra=[[(20. * k + x, y, 0.) for x, y in ((0, 0), (10, 0), (10, 10), (0, 10))] for k in range(1, 7)])
    read = []

    class Couplings(dict):
        def values(self):
            read.append(1)
            return super().values()

    points = [vertex for edge in edges for vertex in (model.edges[edge].start, model.edges[edge].end)]
    mesh = beam_mesh({vertex: model.vertex_position(vertex) for vertex in points},
                     {edge: [(model.edges[edge].start, model.edges[edge].end)] for edge in edges}, {face: (-face,) for face in faces},
                     {face: [face] for face in faces}, {vertex: vertex for vertex in points})
    mesh.couplings = Couplings({1: SimpleNamespace(beam_node=-99, plate_nodes=(-faces[1],), weights=(1.,))})
    assert len(unjoined_beam_ends(model, edges, mesh)) == 6 and len(read) == 1


def test_a_split_near_the_end_changes_nothing():
    """The beam is joined to the plate 60 mm from its end, and split 25 mm from it."""
    made, edge, face = plate_from_a_file((1., 0., 0.), off=8e-9)
    g = made.geometry
    first, second, third = g.add_point(1., 0., -1.), g.add_point(1.025, 0., -1.), g.add_point(3., 0., -1.)
    low = g.add_face([g.add_line(a, b) for points in [g.add_points([(0., 0., -1.), (1., 0., -1. + 4e-10), (1., 1., -1.), (0., 1., -1.)])]
                      for a, b in zip(points, points[1:] + points[:1])], surface=Plane((0., 0., -1.), (1., 0., 0.), (0., 1., 0.)))
    lines = [g.add_line(first, second), g.add_line(second, third)]
    g.add_member(lines, name="Split")
    mesh = beam_mesh({1: (1, 0, -1), 2: (1.025, 0, -1), 3: (1.06, 0, -1), 4: (3, 0, -1)}, {lines[0]: [(1, 2)], lines[1]: [(2, 3), (3, 4)]},
                     {1: (3,)}, {low: [1]}, {first: 1, second: 2, third: 4})
    assert unjoined_beam_ends(g, lines, mesh) == ()
    apart = beam_mesh({1: (1, 0, -1), 2: (1.025, 0, -1), 5: (1.025, 0, -.975), 3: (1.06, 0, -.975), 4: (3, 0, -.975)},
                      {lines[0]: [(1, 2)], lines[1]: [(5, 3), (3, 4)]}, {1: (3,)}, {low: [1]}, {first: 1, second: 2, third: 4})
    assert [item.edges for item in unjoined_beam_ends(g, lines, apart)] == [(lines[0],)]     # no common node at the split
    mesh.shells = {1: (4,)}                                     # joined only far from that end
    assert [(item.edges, item.point) for item in unjoined_beam_ends(g, lines, mesh)] == [((lines[0],), first)]
