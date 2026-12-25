"""Ordinary hulls keep the four plate corners; only an explicit source profile reads the full plate boundary."""
import hashlib
import json

import numpy as np
import pytest

from anyfem import Project
from anyfem.application import floating_apply as fa, floating_prepare as fp, floating_source as fs
from anyfem.model import WetSurface
from anygeometry import OrientedEdge

POSE = fs.MeanPose(np.eye(3), np.zeros(3))
PROFILE = dict(name='faceted_hull_v1', full_panel_limit=2500)


def split_edge_hull():
    """Bottom, one side and one end; the vertical edge they share has an extra vertex 0.25 m above the water."""
    p = Project(); g = p.geometry; vertices = {}; edges = {}

    def vertex(x):
        if x not in vertices:
            vertices[x] = g.add_point(*x)
        return vertices[x]

    def face(points, corners):
        loop = []
        for a, b in zip(points, points[1:] + points[:1]):
            key = tuple(sorted((vertex(a), vertex(b))))
            if key not in edges:
                edges[key] = g.add_line(vertex(a), vertex(b))
            edge = g.edges[edges[key]]
            loop.append(OrientedEdge(edge.id, edge.start == vertex(a)))
        p.add_wet_surface(WetSurface(p.face(g.add_face_from_loop(loop, corners))))

    face([(0., -1., -1.), (0., 1., -1.), (4., 1., -1.), (4., -1., -1.)], (0, 1, 2, 3))
    face([(0., -1., -1.), (4., -1., -1.), (4., -1., .25), (4., -1., 1.), (0., -1., 1.)], (0, 1, 3, 4))
    face([(4., -1., -1.), (4., 1., -1.), (4., 1., 1.), (4., -1., 1.), (4., -1., .25)], (0, 1, 2, 3))
    return p


def corner_key(p):
    """The identity written into saved floating records before the source profiles existed."""
    record = [[int(s.ref.id), ['wet', str(s.fluid_side), None],
               [[int(v), *[float(x).hex() for x in p.geometry.vertex_position(v)]]
                for v in p.geometry.face_corner_vertices(s.ref.id)]] for s in sorted(p.wet_surfaces, key=lambda s: int(s.ref.id))]
    return hashlib.sha256(json.dumps(record).encode()).hexdigest()


def test_a_split_plate_edge_changes_neither_clearance_nor_saved_hull_identity_of_an_ordinary_hull():
    p = split_edge_hull()
    assert fp._vertical_clearance(p, POSE) == 1.0
    assert fs.hull_geometry_key(p) == corner_key(p)


def test_an_ordinary_plate_keeps_its_four_corners_and_a_profile_reads_every_boundary_vertex():
    p = split_edge_hull(); side = int(p.wet_surfaces[1].ref.id)
    assert fs.plate_vertex_ids(p.geometry, side) == tuple(p.geometry.face_corner_vertices(side))
    assert len(fs.plate_vertex_ids(p.geometry, side, full_boundary=True)) == 5
    assert fs.hull_geometry_key(p, full_boundary=True) != fs.hull_geometry_key(p)


@pytest.mark.parametrize('profile', [None, PROFILE])
def test_saved_record_is_compared_with_the_boundary_its_own_settings_select(profile):
    settings = dict(source_profile=profile)
    assert fs.reads_full_boundary(settings) is (profile is not None)
    st = fp.FloatingSettings(components=(fp.FloatingComponent(1., .1, 0., 0.),), times=(0., 1.), water_depth=50.,
                             source_profile=profile)
    assert fs.reads_full_boundary(st) is (profile is not None)
