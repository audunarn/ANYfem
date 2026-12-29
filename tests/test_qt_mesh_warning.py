"""The Qt Results panel tells the coarse-mesh warning of the displayed case."""
import os
from types import SimpleNamespace

import pytest

if os.environ.get("ANYFEM_RUN_QT_TESTS")!="1":
    pytest.skip("set ANYFEM_RUN_QT_TESTS=1 for real Qt widgets",allow_module_level=True)
pytest.importorskip("PySide6")
from test_qt_result_browser import click_entry,qapp,retained,window  # noqa: F401
from test_qt_workbench import settle_result_requests


def test_the_live_report_warns_for_the_displayed_case_only(window,qapp,monkeypatch):
    panel=window.panels["Results"]
    shape=lambda text:SimpleNamespace(info={} if text is None else {"mesh_warning":text},label="s",value=0.0)
    window.solution=SimpleNamespace(shapes=(shape(None),shape("coarse here")),available_fields=lambda:["ux"])
    for name in ("refresh_details","refresh_quantities"):
        monkeypatch.setattr(panel,name,lambda *a,**k:None)
    monkeypatch.setattr("anyfem.ui.qt.tasks._solution_report",lambda *_:"Synthetic live result")
    for index,expected in ((1,True),(0,False),(1,True)):
        window.shape_index=index
        panel.refresh()
        assert ("warning: coarse here" in panel.report.toPlainText())==expected
    window.shape_index=0;panel.refresh()
    panel.frame.setValue(1);qapp.processEvents();settle_result_requests(window,qapp)
    assert "warning: coarse here" in panel.report.toPlainText()
    window.solution=None


def test_a_reopened_report_warns_for_the_displayed_case_only(window,qapp,retained,monkeypatch):
    original=type(retained).metadata
    summary={"mesh_warning":"coarse here","case_mesh_warnings":[None,"coarse here"],"status":"ok"}
    monkeypatch.setattr(type(retained),"metadata",
        lambda self,name,*a:summary if name=="summary" else original(self,name,*a))
    panel=window.panels["Results"]
    for index,expected in ((1,True),(0,False),(1,True)):
        window.shape_index=index
        panel.refresh()
        text=panel.report.toPlainText()
        assert ("warning: coarse here" in text)==expected
        assert "mesh_warning" not in text and ("coarse here" in text)==expected


def test_beam_end_stresses_are_listed_only_when_the_displayed_result_carries_them(window):
    panel=window.panels["Results"]
    def solution(names):
        stress=None if names is None else SimpleNamespace(element_stresses={7:dict.fromkeys(names,1.0)})
        return SimpleNamespace(built=SimpleNamespace(mesh=SimpleNamespace(beams={7:(1,2)},shells={})),
                               _stress=stress)
    for names,expected in ((None,[]),(("axial_stress",),[]),
                           (("bending_stress_y_end1",),["bending_stress_y_end1"])):
        window.solution=solution(names)
        assert [n for n in panel.live_field_names() if "_end" in n]==expected
    window.solution=None


def test_clicking_a_beam_end_stress_displays_that_stress(window,qapp,monkeypatch):
    panel=window.panels["Results"]
    stress=SimpleNamespace(element_stresses={7:{"bending_stress_y_end1":1.0}})
    shape=lambda recovered:SimpleNamespace(info={},label="s",value=0.0,_stress=recovered,
        built=SimpleNamespace(mesh=SimpleNamespace(beams={7:(1,2)},shells={}),fe_model=None))
    window.solution=SimpleNamespace(shapes=(shape(stress),shape(None)),available_fields=lambda:["magnitude","ux"])
    for name in ("refresh_details","refresh_quantities"):
        monkeypatch.setattr(panel,name,lambda *a,**k:None)
    monkeypatch.setattr("anyfem.ui.qt.tasks._solution_report",lambda *_:"Synthetic live result")
    shown=[]
    monkeypatch.setattr(window,"show_results",lambda **_:shown.append(panel.field_name()))
    panel.refresh()
    assert panel.field_name()=="magnitude"
    click_entry(window,qapp,("live_field","bending_stress_y_end1",None))
    assert shown and set(shown)=={"bending_stress_y_end1"}
    # The next shape has not been recovered yet: the choice stays.
    window.shape_index=1;panel.refresh()
    assert panel.field_name()=="bending_stress_y_end1"
    window.solution=None


@pytest.mark.parametrize("inspected",[False,True])
def test_cached_playback_of_saved_frames_refreshes_the_warning(window,qapp,retained,monkeypatch,inspected):
    original=type(retained).metadata
    summary={"mesh_warning":"coarse here","case_mesh_warnings":[None,"coarse here"],"status":"ok"}
    monkeypatch.setattr(type(retained),"metadata",
        lambda self,name,*a:summary if name=="summary" else original(self,name,*a))
    panel=window.panels["Results"]
    window.shape_index=0;panel.refresh();settle_result_requests(window,qapp)
    assert "warning:" not in panel.report.toPlainText()
    monkeypatch.setattr(type(panel),"playback_active",property(lambda self:True))
    from anyfem.post.fields import Field
    scene=SimpleNamespace(faces=(),lines=(),_prepared_result_batches=(None,()),result_field=Field("displacement",node_values={1:0.}))
    monkeypatch.setattr(window.viewport,"show",lambda scene:None)
    monkeypatch.setattr(panel,"_preprocess_context",lambda:"same")
    panel._cached_playback=SimpleNamespace(context="same",load=lambda index,cancel:scene)
    ready=[]
    # Looking at a table leaves the report in place, but it still follows the case.
    panel._inspection_active=inspected
    for index,expected in ((1,True),(0,False),(1,True)):
        panel._set_frame_index(index)
        panel._stream_frame(on_ready=lambda:ready.append(index),on_cancel=lambda:None)
        settle_result_requests(window,qapp)
        assert ready[-1]==index and ("warning: coarse here" in panel.report.toPlainText())==expected
    panel._cached_playback=None


def test_a_changed_warning_does_not_make_the_whole_report_again_nor_replace_an_inspection(window,monkeypatch):
    panel=window.panels["Results"]
    shape=lambda text:SimpleNamespace(info={} if text is None else {"mesh_warning":text},label="s",value=0.0,built=SimpleNamespace())
    window.solution=SimpleNamespace(shapes=(shape(None),shape("coarse here")),available_fields=lambda:["ux"])
    monkeypatch.setattr(panel,"refresh_quantities",lambda *a,**k:None)
    monkeypatch.setattr("anyfem.presentation.engineering_summary.outcome_text",lambda *a:("","#000000"))
    monkeypatch.setattr("anyfem.presentation.engineering_summary.constitutive_summary",lambda *a:"")
    made=[]
    monkeypatch.setattr("anyfem.ui.qt.tasks._solution_report",lambda *_:made.append(1) or "Synthetic live result")
    window.shape_index=0;panel.refresh()
    assert len(made)==1
    for index in (1,0,1):
        window.shape_index=index;panel.refresh_details()
        assert ("warning: coarse here" in panel.report.toPlainText())==(index==1)
    assert len(made)==1
    panel._inspection_active=True;panel.report.setPlainText("values of a probe")
    window.shape_index=0;panel.refresh_details();panel.refresh_report()
    assert panel.report.toPlainText()=="values of a probe"
    panel._inspection_active=False;window.solution=None
