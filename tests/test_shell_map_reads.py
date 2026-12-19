"""``Mesh.shells`` merges quads and triangles on every read; read it once, not per element."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from anymesher import Mesh

import anyfem
from anyfem.ui.visualization import VisualizationStyle
from anyfem.presentation.retained_results import prepare

from test_result_preparation_reductions import preparation_case


def _viewport():
    return SimpleNamespace(
        _face_style=lambda patch: ("", 1.0, True),
        _pick_binding=lambda owners, tag: None,
        visualization=VisualizationStyle(),
    )


def _reads(monkeypatch, elements, complete_nodes, mesh_type=Mesh):
    field, scene, _retained = preparation_case(elements=elements)
    source = scene.result_mesh
    mesh = scene.result_mesh = mesh_type()
    mesh.quads.update({eid: nodes for eid, nodes in source.shells.items()})
    mesh.beams.update(source.beams)
    reads, merged = [], Mesh.shells.fget
    monkeypatch.setattr(Mesh, "shells", property(lambda self: reads.append(1) or merged(self)))
    if complete_nodes:
        for patch in scene.faces:
            patch.polygon_node_ids = [(1, 2, 1)] * len(patch.polygons)
        for line in scene.lines:
            line.point_node_ids = (1, 2)
    batches = prepare(_viewport(), scene)[1]
    monkeypatch.undo()
    assert len(batches) == 2  # faces and lines: the checks are not vacuous
    return len(reads), batches


def _expected(elements):
    # Element k has both nodes at k/(elements+1).
    return np.asarray([k / (elements + 1) for k in range(1, elements + 1)], dtype=np.float32)


def test_display_preparation_never_merges_the_shell_map_of_a_native_mesh(monkeypatch):
    reads, batches = _reads(monkeypatch, 30, complete_nodes=False)
    assert reads == 0
    for mesh, _options in batches:
        np.testing.assert_array_equal(mesh.element_scalars, _expected(30))


def test_custom_mesh_keeps_its_own_shell_property_per_element(monkeypatch):
    class Custom(Mesh):
        pass

    reads, batches = _reads(monkeypatch, 30, complete_nodes=False, mesh_type=Custom)
    assert reads >= 30
    for mesh, _options in batches:
        np.testing.assert_array_equal(mesh.element_scalars, _expected(30))


def test_node_coloured_batches_do_not_compute_unused_element_means(monkeypatch):
    reads, batches = _reads(monkeypatch, 30, complete_nodes=True, mesh_type=type("Custom", (Mesh,), {}))
    assert reads == 0
    for mesh, _options in batches:
        assert mesh.element_scalars is None
        assert mesh.node_scalars is not None


def test_no_source_reads_the_shell_map_inside_a_loop():
    repeated = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
    found = []
    for path in sorted(Path(anyfem.__file__).parent.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, (ast.For, ast.While)):
                body = list(node.body)
            elif isinstance(node, repeated):
                body = [getattr(node, "elt", None), getattr(node, "key", None), getattr(node, "value", None)]
                for index, generator in enumerate(node.generators):
                    body += generator.ifs + ([generator.iter] if index else [])
            else:
                continue
            for part in filter(None, body):
                for inner in ast.walk(part):
                    if isinstance(inner, ast.Attribute) and inner.attr == "shells" and "mesh" in ast.dump(inner.value):
                        found.append(f"{path.name}:{inner.lineno}")
    # output_requests merges once per output request, not once per element.
    assert not sorted({site for site in found if not site.startswith("output_requests.py:")})
