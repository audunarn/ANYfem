"""Work that uses no loads must also run when a load series is named 'default'."""
from types import SimpleNamespace

import numpy as np
import pytest

from anyfem import solve_modal
from anyfem.application.workflow import WorkbenchWorkflow, _execute_analysis_job
from anyfem.model import ProjectError
from anyfem.solve.build import build_fe_model
from test_wet_pressure import _project


def plate():
    project, face = _project([(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)])
    return project, face, project.generate_mesh(.5)


def modal_job(project, mesh):
    return _execute_analysis_job(project=project, solver_function=solve_modal, analysis_name='Modal',
                                 options=dict(mesh=mesh, num_modes=3), progress=lambda message: None)


def built_for_results(project, mesh):
    return WorkbenchWorkflow.built(SimpleNamespace(imported=None, project=project, mesh=mesh))


def test_modal_job_and_imported_results_with_a_default_series():
    project, _face, mesh = plate()
    expected = [shape.value for shape in modal_job(project, mesh).shapes]
    project.add_load_series('default', (0., .5, 1.))
    solution = modal_job(project, mesh)
    assert [shape.value for shape in solution.shapes] == expected and min(expected) > 0
    assert solution.built.load_case is None
    built = built_for_results(project, mesh)
    assert built.load_case is None and set(built.fe_model.mesh.nodes) == set(mesh.nodes)
    # Work that does use the loads still refuses the series instead of leaving them out.
    with pytest.raises(ProjectError, match='load series definition'):
        build_fe_model(project, mesh)


def test_an_ordinary_default_case_is_still_the_named_case():
    project, face, mesh = plate()
    project.load_case('default').add_pressure(project.face(face), 1000.)
    assert modal_job(project, mesh).built.load_case.name == 'default'
    assert built_for_results(project, mesh).load_case.name == 'default'
