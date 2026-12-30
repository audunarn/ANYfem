from types import SimpleNamespace
import pytest

from anyfem.model.records import ResultQuantityDescriptor
from anyfem.presentation.result_browser import result_entries


class MetadataDataset:
    field_keys=("stress_tensor","strain_tensor","displacement","energy")
    history_keys=("load_displacement",);table_keys=("stress_tensor_element_ids","strain_tensor_element_ids","displacement_node_ids")
    def field(self,key):
        family=key.split("_")[0]
        desc=ResultQuantityDescriptor(key,family.capitalize(),"global" if key=="energy" else "node" if key=="displacement" else "element",
            "Pa" if family=="stress" else "m" if family=="displacement" else "1",
            ("ux","uy","uz") if family=="displacement" else ("xx","yy","xy") if family in {"stress","strain"} else ())
        def read(*_):raise AssertionError("catalog read a field array")
        return SimpleNamespace(descriptor=desc,shape=(1,1,len(desc.components)),read=read)


def test_catalog_groups_every_advertised_component_without_reading_arrays():
    entries=result_entries(dataset=MetadataDataset())
    for family,key in (("Stress","stress_tensor"),("Strain","strain_tensor"),("Displacement","displacement")):
        found=[entry for entry in entries if entry.key==key]
        assert found and all(entry.path[1]==family for entry in found)
        assert all(entry.unit for entry in found)
        assert len([entry for entry in found if entry.component is not None])==3
    assert not any(entry.kind=="field" and entry.key=="energy" for entry in entries)
    assert not any(entry.label=="Component norm" and entry.key=="energy" for entry in entries)
    assert not any("Von Mises"==entry.label for entry in entries)
    assert any(entry.kind=="history" for entry in entries)


def test_live_field_catalog_preserves_names_and_does_not_invent_strain():
    fields=("magnitude","ux","uy","uz","rx","von_mises","membrane_xx","bending_yy","top_xy","bottom_xx","axial_stress")
    entries=result_entries(live_fields=fields)
    assert {entry.key for entry in entries}==set(fields)
    assert next(entry for entry in entries if entry.key=="membrane_xx").path==("Live fields","Stress","Membrane")
    assert next(entry for entry in entries if entry.key=="axial_stress").path[-1]=="Beam"
    assert not any("Strain" in entry.path for entry in entries)
    assert result_entries(live_fields=("equivalent_plastic_strain",))[0].path[-1]=="Strain"


def test_unknown_saved_component_refuses_before_reading_or_rendering():
    from anyfem.presentation.scene import build_persisted_result_scene
    with pytest.raises(ValueError,match="no saved component"):
        build_persisted_result_scene(None,None,MetadataDataset(),"stress_tensor",component="not_present")


def test_owner_live_quantity_descriptors_keep_every_advertised_component():
    from anyfesolver import ResultQuantity
    descriptor=ResultQuantity("strain.tensor","Strain tensor","element",("xx","yy","xy"),"1")
    entries=result_entries(live_quantities=(descriptor,))
    assert {entry.component for entry in entries}=={None,"xx","yy","xy"}
    assert all(entry.path[:2]==("Live quantities","Strain") for entry in entries)


def test_beam_end_bending_stresses_have_a_unit_and_a_place_but_are_not_promised():
    from anyfem.post.fields import available_fields, field_unit

    names = [f"bending_stress_{axis}_end{end}" for axis in "yz" for end in (1, 2)]
    entries = result_entries(live_fields=names)
    assert [entry.label for entry in entries] == [
        "Bending stress y, end 1", "Bending stress y, end 2", "Bending stress z, end 1", "Bending stress z, end 2"]
    assert all(entry.path == ("Live fields", "Stress", "Beam") and entry.unit == "Pa" for entry in entries)
    assert all(field_unit(name) == "Pa" for name in names)
    assert not set(names) & set(available_fields())


def test_retained_beam_end_stresses_sit_under_beam():
    from types import SimpleNamespace

    from anyfem.presentation.result_browser import result_entries

    def field(key):
        return SimpleNamespace(descriptor=SimpleNamespace(
            quantity_id=key, label=key, location="element", unit="Pa", components=()))

    names = ["bending_stress_y_end1", "stress"]
    dataset = SimpleNamespace(field_keys=names, field=field, history_keys=(),
                              table_keys=tuple(f"{key}_element_ids" for key in names))
    paths = {entry.key: entry.path for entry in result_entries(dataset=dataset) if entry.kind == "field"}
    assert paths["bending_stress_y_end1"][:3] == ("Retained fields", "Stress", "Beam")
    assert "Beam" not in paths["stress"]


def test_beam_end_stresses_of_a_written_and_reopened_artifact_sit_under_beam(tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from anyfem import solve_linear_static
    from anyfem.io.artifacts import ArtifactStore
    from anyfem.io.result_artifact import result_artifact_payload
    from test_mesh_check import strip_project

    solution = solve_linear_static(strip_project(), target_size=0.6)
    stresses = {key: dict(values) for key, values in solution.stresses().element_stresses.items()}
    for key in solution.built.mesh.beams:  # not every solver version reports them
        stresses[key]["bending_stress_y_end1"] = np.array([1.0e6])
    solution._stress = SimpleNamespace(element_stresses=stresses)
    store = ArtifactStore(tmp_path / "ends.anyfem")
    artifact = store.write_result(job_id="job", document_id="document", mesh_id="mesh", model_hash="model",
                                  mesh_hash="mesh", analysis_hash="analysis",
                                  **result_artifact_payload(solution).write_result_inputs())
    entries = [entry for entry in result_entries(dataset=store.open_result(artifact))
               if entry.key == "stress_bending_stress_y_end1"]
    assert entries and all(entry.unit == "Pa" for entry in entries)
    assert all(entry.path[:3] == ("Retained fields", "Stress", "Beam") for entry in entries)
    assert {entry.path[3] for entry in entries if len(entry.path) > 3} == {"Bending stress y, end 1"}
