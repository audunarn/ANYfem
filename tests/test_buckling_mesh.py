"""The setting "mesh for buckling": off, nothing changes; on, two rows of elements each way in the panels that can be checked."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from anyfem.application import examples
from anyfem.buckling_mesh import checkable_panels
from anyfem.mesh_jobs import mesh_semantic_hash as semantic_hash
from anyfem.model.project import ProjectError
from anyfem.native_meshing import NativeMeshSettings
from anyfem.panel_mesh import element_corners
from test_panel_buckling import strip

pytest.importorskip("anybuckling")


def mesh_semantic_hash(mesh):
    return semantic_hash(mesh, model_hash="", mesh_input_hash="")


def rows(mesh, frames, number):
    """Rows of elements along the length and along the width, from the places of the elements alone."""
    frame = frames[number]
    middle = np.array([np.mean(element_corners(mesh, element), axis=0) for element in mesh._anyfem_panels.elements[number]]) - frame.origin
    return tuple(len(np.unique((middle @ way).round(6))) for way in (frame.along, frame.across))


def one_row(project, mesh):
    good, frames = checkable_panels(project, mesh._anyfem_panels.panels)
    return {number for number in good if min(rows(mesh, frames, number)) < 2}


def strips():
    """A plate with a stiffener in the middle, 3 x 0.6 m on each side of it, on upright plates with a free edge; elements of 0.5 m."""
    project = strip(1.2)
    project.target_size = .5
    return project


def all_rows(project, mesh):
    """Of the panels that can be checked, and of the others that lie the long way."""
    good, frames = checkable_panels(project, mesh._anyfem_panels.panels)
    others = [number for number, frame in enumerate(frames) if number not in good and frame is not None and frame.length > 2.9]
    assert len(good) == 2 and len(others) == 4
    return {rows(mesh, frames, number) for number in good}, {rows(mesh, frames, number) for number in others}


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_off_is_the_mesh_of_before_and_on_gives_two_rows(order):
    project = examples.floating_barge_section()
    project.set_element_order(order)
    usual = project.generate_mesh()
    assert "mesh_for_buckling" not in project._last_mesh_execution
    assert mesh_semantic_hash(project.generate_mesh(mesh_for_buckling=False)) == mesh_semantic_hash(usual)
    ready = sum(panel.status == "ready" for panel in usual._anyfem_panels.panels)       # with or without the 40 that have a free end
    assert ready in (81, 121) and len(one_row(project, usual)) == ready - 13
    finer = project.generate_mesh(mesh_for_buckling=True)
    assert not one_row(project, finer)
    record = project._last_mesh_execution["mesh_for_buckling"]
    assert record["checkable"] == ready and record["edges"] and not record["problem"] and not record["kept_by_user"]
    assert len(usual.quads) < len(finer.quads) < 3 * len(usual.quads)
    assert mesh_semantic_hash(project.generate_mesh()) == mesh_semantic_hash(usual)     # and nothing stays behind


def test_only_across_the_short_side_is_refined():
    project = strips()
    assert all_rows(project, project.generate_mesh()) == ({(6, 1)}, {(6, 1)})
    assert all_rows(project, project.generate_mesh(mesh_for_buckling=True)) == ({(6, 2)}, {(6, 1)})    # a free edge: refused


def test_panels_that_are_refused_for_another_reason_ask_for_nothing():
    project = strips()
    project.plate_sections["P"] = replace(project.plate_sections["P"], material="gone")
    before = project.generate_mesh()
    after = project.generate_mesh(mesh_for_buckling=True)
    assert mesh_semantic_hash(after) == mesh_semantic_hash(before)
    record = project._last_mesh_execution["mesh_for_buckling"]
    assert record["edges"] == record["checkable"] == 0 and not record["problem"]


def test_a_mesh_that_is_fine_enough_stays_the_same():
    project = strips()
    project.target_size = .2
    assert mesh_semantic_hash(project.generate_mesh(mesh_for_buckling=True)) == mesh_semantic_hash(project.generate_mesh())
    assert project._last_mesh_execution.get("mesh_for_buckling") is None


def test_numbers_of_elements_from_the_user_are_kept():
    project = strips()
    ends = {edge: project.geometry.sample_edge(edge, np.array([0., 1.])) for edge in project.geometry.edges}
    edge = next(edge for edge, points in ends.items() if np.allclose(points[:, (0, 2)], 0) and np.ptp(points[:, 1]) > 1)
    mesh = project.generate_mesh(overrides={edge: 2}, mesh_for_buckling=True)
    assert len(one_row(project, mesh)) == 2                                     # one element on each side of the stiffener
    assert project._last_mesh_execution["mesh_for_buckling"]["kept_by_user"] == 2


def test_the_stored_setting_counts_unless_the_call_says_otherwise():
    project = strips()
    asked = project.generate_mesh(mesh_for_buckling=True)
    project.native_mesh_settings = NativeMeshSettings.create(.5, parameters={"mesh_for_buckling": True})
    assert mesh_semantic_hash(project.generate_mesh()) == mesh_semantic_hash(asked)
    assert len(project.generate_mesh(mesh_for_buckling=False).quads) < len(asked.quads)
    with pytest.raises(ProjectError, match="True or False"):
        project.generate_mesh(mesh_for_buckling=1)


def test_smart_mapped_gets_a_smaller_size_everywhere():
    """It takes no numbers of elements on edges, so that a smaller element size in the whole model does it."""
    project = strips()
    before = project.generate_mesh(strategy="smart_mapped")
    assert len(one_row(project, before)) == 2
    after = project.generate_mesh(strategy="smart_mapped", mesh_for_buckling=True)
    assert not one_row(project, after)
    record = project._last_mesh_execution["mesh_for_buckling"]
    assert record["edges"] == 0 and record["size_everywhere"] == pytest.approx(.3)
