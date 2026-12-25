"""A load series may be named 'default'.  Floating services need the hull, never that case's loads."""
from types import SimpleNamespace

import numpy as np
import pytest

from floating_pipeline_helpers import PANEL, case, fa, ff, fp, fsrc, settings, synthetic_snapshot  # noqa: F401 (case is a fixture)


@pytest.fixture
def applied(case, tmp_path, monkeypatch):
    from anyfem.document import canonical_hash
    from anyfem.io.project_file import project_from_dict, project_to_dict
    p, m, b, props, rec, comp, _ = case
    source = fsrc.prepare_source(p, m, fp._pose(rec), fsrc.prepare_target_cells(p, m, fp._pose(rec)), panel_size=PANEL)
    cache = tmp_path / 'families'
    ff.save_family_snapshot(cache, synthetic_snapshot(source, rec, comp))

    def eta(snaps, src, Hq, evaluator=None):
        points = src.vertices[np.abs(src.vertices[:, 2]) < 1e-12]
        return dict(points=points, eta_total=np.zeros((1, len(points)), complex))
    monkeypatch.setattr(fp, '_waterline_eta', eta)
    st = settings(comp, times=(0., .01))
    out = fp.prepare_from_pose(p, m, st, rec, cache_dir=cache, built=b, props=props)
    path = tmp_path / 'record.npz'
    fa.save_prepared(out, path)
    project = project_from_dict(project_to_dict(p))
    fa.ApplyFloatingLoad(dict(
        name='default', record_path=str(path), selected_times=[0., .01], window=[0., .01],
        array_sha256=out.history.array_sha256, input_document_hash=canonical_hash(project_to_dict(project)),
        replace=False)).do(project)
    assert project.load_cases['default'].times is not None
    return SimpleNamespace(project=project, mesh=m, settings=st, record=rec, path=path, cache=cache, props=props)


def test_inspect(applied):
    from anyfem.application.floating_inspection import inspect_record
    view = inspect_record(applied.path, applied.project, applied.mesh, 0.)
    assert view['time'] == 0. and np.isfinite(view['total_resultant']).all()


def test_estimate(applied, monkeypatch):
    from anyfem.application.floating_job import estimate_floating_job
    from anyfem.io.project_file import project_to_dict
    from anymesher.serialize import mesh_to_dict
    monkeypatch.setattr(fp, 'solve_equilibrium', lambda *a, **k: applied.record)
    result = estimate_floating_job(document=project_to_dict(applied.project), mesh_data=mesh_to_dict(applied.mesh),
                                   settings=applied.settings, cache_directory=str(applied.cache))
    assert result['mass'] == applied.props.mass and result['missing_families'] == 0


def test_pressure_view(applied):
    from anyloads.floating_history import FloatingCoupledLoadHistory
    from anyfem.application.floating_pressure_view import _validate_current_inputs
    history = FloatingCoupledLoadHistory.from_payload(applied.path.read_bytes())
    _validate_current_inputs(history, applied.project, applied.mesh)


def test_floating_transient_dialog(applied):
    pytest.importorskip('PySide6')
    from anyfem.application.floating_mass import dry_mass_properties
    from anyfem.ui.qt import floating_transient as ft
    owner = next(c for c in vars(ft).values() if isinstance(c, type) and '_default_fe_model' in vars(c))
    model = owner._default_fe_model(SimpleNamespace(app=SimpleNamespace(project=applied.project, mesh=applied.mesh)))
    assert dry_mass_properties(model).mass == applied.props.mass
