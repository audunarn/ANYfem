"""Panels of a model with gaps in its numbers: a plate, a line and a member were deleted, and a mesh job numbers its copy without gaps."""
import numpy as np
import pytest
from anygeometry import EntityRef

from anyfem.application.panel_check import calculate, load_choices, payload_of
from anyfem.commands import DeleteEntity
from anyfem.model.attributes import LoadCase, Pressure, Support
from anyfem.solve.run import solve_linear_static_many
from test_plate_panels import DECK, beam, model, panels, plate, supported

FAR = ((20, 0, 0), (24, 0, 0), (24, 2, 0), (20, 2, 0))


def deck(delete):
    """Two plates with stiffeners over the seam, a girder, and a stiffener that ends inside; first a plate and a beam far away."""
    project = model()
    del project.plate_sections["lost"]                      # its material is missing
    far, line = plate(project, FAR), beam(project, (20, 5, 0), (24, 5, 0))
    member, = project.geometry.members_using_edge(line)
    plates = [plate(project, DECK), plate(project, [(x + 4, y, z) for x, y, z in DECK], "Q")]
    for y in (.5, 1., 1.5):
        beam(project, (0, y, 0), (8, y, 0))
    beam(project, (4, 0, 0), (4, 2, 0), "girder")
    beam(project, (5, .25, 0), (7, .25, 0), "flat")
    supported(project, ((0, 0, 0), (8, 0, 0), (8, 2, 0), (0, 2, 0)))
    if delete:
        DeleteEntity(EntityRef("face", far)).do(project)
        project.edge_sections.pop(line)
        project.geometry.remove_member(member)
        DeleteEntity(EntityRef("edge", line)).do(project)
        assert far not in project.geometry.faces and line not in project.geometry.edges and member not in project.geometry.members
    return project, plates, far


def places_of(mesh, elements):
    return sorted(tuple(np.round(np.mean([mesh.nodes[node] for node in mesh.corners_of(element)], axis=0), 9)) for element in elements)


def test_the_view_shows_the_plates_by_their_own_numbers():
    (whole, _plates, far), (gaps, _same, _far) = deck(False), deck(True)
    expected = [panel for panel in panels(whole).panels if panel.cells[0][0] != far]
    assert panels(gaps).panels == tuple(expected) and sum(panel.status == "ready" for panel in expected) > 3        # both routes, see ``panels``


def test_the_mesh_has_the_same_panels_and_elements():
    (whole, _plates, far), (gaps, _same, _far) = deck(False), deck(True)
    one, other = whole.generate_mesh(.25, order="linear"), gaps.generate_mesh(.25, order="linear")
    found, kept = one._anyfem_panels, other._anyfem_panels
    assert not kept.problem and not any(kept.reasons)
    rows = [(panel, places_of(one, own)) for panel, own in zip(found.panels, found.elements) if panel.cells[0][0] != far]
    assert rows == [(panel, places_of(other, own)) for panel, own in zip(kept.panels, kept.elements)]


@pytest.mark.parametrize("first", [False, True])
def test_a_beam_without_a_section_is_not_in_the_mesh_and_does_not_matter(first):
    """With the last number, and with the first one, which leaves a gap in the mesh job."""
    def found(places):
        project = model()
        del project.plate_sections["lost"]
        if places and first:
            beam(project, *places, None)
        plate(project, DECK)
        beam(project, (0, 1, 0), (4, 1, 0))
        supported(project)
        if places and not first:
            beam(project, *places, None)
        mesh = project.generate_mesh(.5, order="linear")
        panels_ = mesh._anyfem_panels
        assert not panels_.problem and not any(panels_.reasons)
        return [(panel.cells, panel.length, panel.width, panel.status, places_of(mesh, own))
                for panel, own in zip(panels_.panels, panels_.elements)]
    assert found(((20, 5, 0), (24, 5, 0))) == found(None)


def test_a_changed_section_is_taken_from_the_right_plate_in_the_next_mesh():
    """The preparation is kept for the next mesh, and only the sections are read again."""
    project, plates, _far = deck(True)

    def sections():
        found = project.generate_mesh(.25, order="linear")._anyfem_panels
        assert not found.problem and not any(found.reasons)
        return {face: {panel.thickness for panel in found.panels if panel.cells[0][0] == face} for face in plates}
    assert sections() == {plates[0]: {.012}, plates[1]: {.02}}
    project.face_sections[plates[1]] = "P again"
    assert sections() == {plates[0]: {.012}, plates[1]: {.012}}


def test_the_check_gives_the_same_usage_factors():
    pytest.importorskip("anybuckling.panels")

    def usage(delete):
        project, plates, far = deck(delete)
        project.load_cases["pressure"] = LoadCase("pressure", pressures=[Pressure(EntityRef("face", face), 2e4) for face in plates])
        edges = {use.edge for face in project.geometry.faces.values() for use in face.loop} | set(project.edge_sections)
        for point in {point for edge in edges for point in (project.geometry.edges[edge].start, project.geometry.edges[edge].end)}:
            project.supports.append(Support(f"point {point}", EntityRef("vertex", point), dict.fromkeys(("ux", "uy", "uz", "rx", "ry", "rz"), 0.)))
        mesh = project.generate_mesh(.25, order="linear")
        solution = solve_linear_static_many(project, mesh=mesh, load_cases=("pressure",), load_tolerance=None)
        run = calculate(payload=payload_of(solution), loads=load_choices(solution), method="rp-c201")
        return [(panel, results[0].use, results[0].reasons) for panel, results in zip(mesh._anyfem_panels.panels, run.results) if panel.cells[0][0] != far]
    whole, gaps = usage(False), usage(True)
    assert [row[::2] for row in gaps] == [row[::2] for row in whole]
    found = [(one[1], other[1]) for one, other in zip(whole, gaps) if one[1] is not None]
    assert len(found) > 3 and all(other == pytest.approx(one, rel=1e-9) for one, other in found)
