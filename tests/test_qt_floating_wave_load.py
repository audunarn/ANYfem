"""Floating linear-response mode in the wave dialog: exclusivity with Follow surface, restoring the fixed-body choices, strict kwargs.

Opt-in Qt node (same gate and fixture as test_qt_wave_load).  No worker is started here; the Prepare/Apply worker path is covered
headlessly by diagnostics/test_floating_pipeline.py and the gated production node.
"""
import os
from pathlib import Path

import pytest

if os.environ.get('ANYFEM_RUN_QT_TESTS') != '1':
    pytest.skip('Qt opt-in', allow_module_level=True)
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from test_qt_geometry_actions import qapp, window
from test_qt_wave_load import opened, wait


def test_floating_mode_locks_follow_restores_fixed_choices_and_builds_strict_worker_kwargs(window, qapp, tmp_path):
    panel = opened(window, qapp)
    QTest.mouseClick(panel.wave_button, Qt.LeftButton); qapp.processEvents()
    d = panel._wave_dialog
    d.hydrostatic.setChecked(False)
    d.body_mode.setCurrentIndex(d.body_mode.findData('floating')); qapp.processEvents()
    assert d.floating_selected() and not d.follow.isChecked() and not d.follow.isEnabled()
    assert d.hydrostatic.isChecked() and not d.hydrostatic.isEnabled()          # floating owns static + gravity + inertia
    d.floating_fields['equilibrium_python'].setText('python-runtime')
    d.floating_fields['owner_wheel'].setText('owner.whl')
    d.floating_fields['envelope_extra_face_ids'].setText('3, 4')
    d.floating_dev.setChecked(True)
    window.path = str(tmp_path / 'p.anyfem')
    kwargs = d.floating_kwargs(d.settings())
    floating = kwargs['settings']['floating']
    assert floating['envelope_extra_face_ids'] == (3, 4) and floating['allow_development'] is True
    assert floating['allow_native_solve'] is False and kwargs['settings']['wave']['follow_surface'] is False
    d.body_mode.setCurrentIndex(d.body_mode.findData('fixed')); qapp.processEvents()
    assert not d.floating_selected() and d.follow.isEnabled() and not d.hydrostatic.isChecked()   # user's choice restored


def test_relative_project_path_yields_an_absolute_record_path_and_an_enterable_publication_workspace(window, qapp, tmp_path, monkeypatch):
    from anyfem.application.floating_job import owned_publication_workspace
    panel = opened(window, qapp)
    QTest.mouseClick(panel.wave_button, Qt.LeftButton); qapp.processEvents()
    d = panel._wave_dialog
    d.body_mode.setCurrentIndex(d.body_mode.findData('floating')); qapp.processEvents()
    (tmp_path / 'rel').mkdir()
    monkeypatch.chdir(tmp_path)
    window.path = os.path.join('rel', 'p.anyfem')                       # a project opened from a RELATIVE path
    kwargs = d.floating_kwargs(d.settings())
    record = Path(kwargs['record_path'])
    assert record.is_absolute() and record.parent == (tmp_path / 'rel').resolve()
    with owned_publication_workspace(record) as workspace:             # previously refused: "must be absolute"
        assert workspace.is_dir() and workspace.parent == record.parent
    assert not workspace.exists()


@pytest.mark.parametrize('profile',[
    dict(name='faceted_hull_v1',full_panel_limit=2500),
    dict(name='faceted_quad_hull_v1',full_panel_limit=4000),
])
def test_faceted_hull_profile_is_preserved_in_worker_kwargs(window,qapp,tmp_path,profile):
    panel=opened(window,qapp)
    QTest.mouseClick(panel.wave_button,Qt.LeftButton);qapp.processEvents()
    d=panel._wave_dialog
    d.body_mode.setCurrentIndex(d.body_mode.findData('floating'));qapp.processEvents()
    d._source_profile=profile
    d.floating_fields['source_resolution'].setText('')
    window.path=str(tmp_path/'l01.anyfem')
    assert d.floating_kwargs(d.settings())['settings']['floating']['source_profile']==d._source_profile


def test_waterline_label_distinguishes_realization_from_amplitude_bound():
    from anyfem.ui.qt.wave_load import _floating_waterline_text
    report=dict(minimum_m=-.07,maximum_m=.03,minimum_time_s=4.,maximum_time_s=2.,extrema_error_bound_m=.001,interval_s=[0.,10.])
    text=_floating_waterline_text(dict(waterline_history=report,waterline_envelope_m=2.))
    assert '-0.07 m at 4 s' in text and '+0.03 m at 2 s' in text
    assert 'amplitude-sum bound 2 m (diagnostic only)' in text
    assert 'prepared interval 0–10 s' in text
    assert 'zero dynamic load' in _floating_waterline_text(dict(static=True,waterline_envelope_m=0.))
    with pytest.raises(ValueError,match='revalidate'):
        _floating_waterline_text(dict(waterline_envelope_m=2.,static=False))


def test_saved_floating_prepare_uses_embedded_offline_revalidation(window,qapp,tmp_path,monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from anyloads.floating_history import FloatingCoupledLoadHistory,BINDING_KEYS
    import anyfem.ui.qt.wave_load as module
    panel=opened(window,qapp);QTest.mouseClick(panel.wave_button,Qt.LeftButton);qapp.processEvents();d=panel._wave_dialog
    d.body_mode.setCurrentIndex(d.body_mode.findData('floating'));qapp.processEvents()
    d._editing_history=FloatingCoupledLoadHistory([1.],[1.],[0.],{k:np.zeros((1,1,6),complex) for k in ('pressure','weight','inertia')},
        np.zeros((1,6)),(1,),'a'*64,{k:k for k in BINDING_KEYS},payload=b'embedded-route-control')
    d.body_mode_changed();window.path=str(tmp_path/'project.anyfem')
    calls=[]
    def runner(kwargs,parent):
        calls.append(kwargs);return SimpleNamespace(start=lambda:None,isRunning=lambda:False)
    monkeypatch.setattr(module,'WaveCalculation',runner)
    monkeypatch.setattr(d,'_bind_runner',lambda runner,stage:setattr(d,'runner',runner))
    assert 'no BEM' in d.prepare_button.text()
    d.start();assert calls[-1]['_wave_stage']=='floating_reopen'
    assert calls[-1]['record_payload']==d._editing_history.payload
    d.start(repair_cache=True);assert calls[-1]['_wave_stage']=='floating' and 'record_payload' not in calls[-1]
    d.deadline.stop()
