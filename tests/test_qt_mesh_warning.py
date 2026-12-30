"""The Qt Results panel tells the one coarse-mesh warning of a result, whichever case is displayed."""
import os
from types import SimpleNamespace

import pytest

if os.environ.get("ANYFEM_RUN_QT_TESTS")!="1":
    pytest.skip("set ANYFEM_RUN_QT_TESTS=1 for real Qt widgets",allow_module_level=True)
pytest.importorskip("PySide6")
from test_qt_result_browser import click_entry,qapp,retained,window  # noqa: F401
from test_qt_workbench import settle_result_requests


def test_the_live_report_tells_the_warning_of_the_result(window,monkeypatch):
    panel=window.panels["Results"]
    mesh=SimpleNamespace(num_nodes=1,shells={},beams={})
    shapes=tuple(SimpleNamespace(info={},label=name,value=0.0) for name in "ab")
    window.solution=SimpleNamespace(shapes=shapes,available_fields=lambda:["ux"],summary=lambda:"solved",
        built=SimpleNamespace(mesh=mesh,project=SimpleNamespace(name="deck")),info={"mesh_warning":"coarse here"})
    for name in ("refresh_details","refresh_quantities"):
        monkeypatch.setattr(panel,name,lambda *a,**k:None)
    for index in (0,1):
        window.shape_index=index;panel.refresh()
        assert panel.report.toPlainText().count("warning: coarse here")==1
    window.solution.info={};panel.refresh()
    assert "warning" not in panel.report.toPlainText()
    window.solution=None


def test_a_reopened_report_tells_the_warning_of_the_result(window,qapp,retained,monkeypatch):
    original=type(retained).metadata
    summary={"mesh_warning":"coarse here","status":"ok"}
    monkeypatch.setattr(type(retained),"metadata",
        lambda self,name,*a:summary if name=="summary" else original(self,name,*a))
    panel=window.panels["Results"]
    for index in (0,1):
        window.shape_index=index;panel.refresh()
        text=panel.report.toPlainText()
        assert text.count("coarse here")==1 and text.endswith("\nwarning: coarse here") and "mesh_warning" not in text
    assert summary["mesh_warning"]=="coarse here"
    summary.pop("mesh_warning");panel.refresh()
    assert "warning" not in panel.report.toPlainText()
    summary="Solver complete";panel.refresh()  # what an old result may have saved
    assert "Solver complete" in panel.report.toPlainText()


def test_beam_end_stresses_are_listed_only_when_the_displayed_result_carries_them(window):
    panel=window.panels["Results"]
    def solution(names):  # the first beam reports only its axial stress
        stress=None if names is None else SimpleNamespace(element_stresses={6:{"axial_stress":1.0},7:dict.fromkeys(names,1.0)})
        return SimpleNamespace(built=SimpleNamespace(mesh=SimpleNamespace(beams={6:(1,2),7:(1,2)},shells={})),
                               _stress=stress)
    for names,expected in ((None,[]),(("axial_stress",),[]),
                           (("bending_stress_y_end1",),["bending_stress_y_end1"])):
        window.solution=solution(names)
        assert [n for n in panel.live_field_names() if "_end" in n]==expected
    # Every beam counts, not the first that has any.
    window.solution=solution(("bending_stress_y_end1",))
    window.solution._stress.element_stresses[6]["bending_stress_y_end2"]=1.0
    assert [n for n in panel.live_field_names() if "_end" in n]==["bending_stress_y_end1","bending_stress_y_end2"]
    # The displayed shape decides, not another one that carries more.
    window.solution=SimpleNamespace(shapes=(solution(("axial_stress",)),solution(("bending_stress_y_end1",))))
    assert not [n for n in panel.live_field_names() if "_end" in n]
    window.solution=None


def test_the_list_of_beam_end_stresses_keeps_no_recovery_and_looks_at_few_beams(window):
    import gc,weakref

    class Stress:
        looked=0
        @property
        def element_stresses(self):
            Stress.looked+=1
            return {}
    panel,stress=window.panels["Results"],Stress()
    window.solution=SimpleNamespace(built=SimpleNamespace(mesh=SimpleNamespace(beams=dict.fromkeys(range(80000)),shells={})),_stress=stress)
    panel.live_field_names()
    assert 0<Stress.looked<=1000
    gone=weakref.ref(stress)
    window.solution=stress=None
    gc.collect()
    assert gone() is None


@pytest.mark.parametrize("batch",[False,True])
def test_a_recovery_released_while_the_list_is_made_does_not_matter(window,batch):
    class Shape:
        built=SimpleNamespace(mesh=SimpleNamespace(beams=dict.fromkeys(range(3)),shells={}));info={}
        asked=0
        @property
        def _stress(self):  # there at the first look, released by a worker after it
            self.asked+=1
            return SimpleNamespace(element_stresses={2:{"bending_stress_y_end1":1.0}}) if self.asked==1 else None
    empty=SimpleNamespace(built=Shape.built,_stress=None,info={})
    window.solution=SimpleNamespace(shapes=(empty,Shape())) if batch else Shape()
    assert "bending_stress_y_end1" in window.panels["Results"].live_field_names()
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
