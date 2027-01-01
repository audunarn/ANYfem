"""Persisted publication of a prepared GPU frame is charged once, in full, before it is shown."""
import sys
from types import MappingProxyType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from anyfem.application.workflow import WorkbenchWorkflow
from anyfem.post.access import LiveResultAccess
from anyfem.post.fields import Field
from anyfem.presentation.retained_results import prepared_publication_bytes
from anyfem.ui.scene import FacePatch, MeshEntityRef, Scene
from anypostfe.errors import WorkingSetError


class Ledger:
    """Records the reservation protocol and what was on screen at each step."""

    def __init__(self, shown, limit=10**12):
        self.events, self.shown, self.limit = [], shown, limit

    def reserve_publication(self, field, size):
        self.events.append(("reserve", size, len(self.shown)))
        if size > self.limit:
            raise WorkingSetError("cap")
        return size

    def commit_publication(self, reservation):
        self.events.append(("commit", reservation, len(self.shown)))

    def discard_publication(self):
        self.events.append(("discard", None, len(self.shown)))

    def reserved(self):
        return [e[1] for e in self.events if e[0] == "reserve"]


def frame(prepared=True, attributes=True, scalars=6):
    points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    scene = Scene(faces=[FacePatch(MeshEntityRef("element", 1), [points], ["red"])],
                  result_field=Field("sx", "Pa", element_values={1: 2., 2: 3.}),
                  result_mesh=SimpleNamespace(shells={1: (1, 2, 3, 4)}, beams={}))
    if attributes:
        scene._result_attributes_prepared = True
    if prepared:
        batch = SimpleNamespace(element_scalars=np.zeros(scalars, dtype=np.float32), node_scalars=None)
        scene._prepared_result_batches = (b"digest", [(batch, {})], None, [], ())
    return scene


def app_for(ledger_limit=10**12, *, mode="results", backend="gpu", hidden=None, previous="old"):
    shown = []

    class App(WorkbenchWorkflow):
        # Plain attributes stand in for the controller-owned fields, as in test_result_display_speed.
        solution = project = mesh = active_job_id = None
        result_datasets = {}
        _view_mode = mode

        def prepare_result_dataset(self, *args, **kwargs):
            return False

        def active_case(self):
            return "case"

        def _update_view_label(self):
            pass

        def set_status(self, *args, **kwargs):
            pass

        def _request_result(self, load, publish, **kwargs):
            self.captured = publish

    app = App()
    dataset = SimpleNamespace(field_keys=(), table_keys=(), identity={})
    app.active_job_id = "job"
    app.result_datasets = {"job": dataset}
    app.project = SimpleNamespace(jobs={})
    app._show_attributes = SimpleNamespace(get=lambda: False)
    app._persisted_drawing = previous
    viewport = SimpleNamespace(visualization=SimpleNamespace(show_beam_sections=False), active_backend=backend,
                               _retained_result=None, _scene=None, show=shown.append)
    if hidden is not None:
        viewport.effective_hidden = lambda: hidden
    app.viewport = viewport
    app.panels = {"Results": SimpleNamespace(
        colormap=lambda: None, display_units=lambda: "SI (m / Pa)", show_result_nodes=lambda: False,
        show_result_supports=lambda: False, show_result_loads=lambda: False, show_result_masses=lambda: False,
        show_imperfect_reference=lambda: False)}
    app._live_result_access = Ledger(shown, ledger_limit)
    return app, shown


def publish(app, scene):
    with patch("anyfem.presentation.frame_updates.snapshot", lambda view: None), \
         patch("anyfem.application.workflow.geometry_style_key", lambda style: ()), \
         patch("anyfem.application.workflow.persisted_geometry_source", lambda *a: None), \
         patch("anyfem.ui.scene.persisted_reference_key", lambda *a: None):
        app.show_persisted_result("sx", scale=0)
        return app.captured(scene)


def full_bytes(scene, scalars=6):
    return prepared_publication_bytes(scene.result_field, scene, 4 * scalars)


def test_a_prepared_frame_in_results_reserves_once_in_full_before_it_is_shown():
    app, shown = app_for()
    scene = frame()
    publish(app, scene)
    ledger = app._live_result_access
    assert ledger.reserved() == [full_bytes(scene)]
    assert [e[0] for e in ledger.events] == ["reserve", "commit"]
    assert ledger.events[0][2] == 0 and shown == [scene]


def test_refusal_of_the_full_reservation_shows_nothing_and_keeps_the_previous_drawing():
    scene = frame()
    app, shown = app_for(full_bytes(scene) - 1)
    with pytest.raises(WorkingSetError):
        publish(app, scene)
    assert not shown and app._persisted_drawing == "old"
    assert [e[0] for e in app._live_result_access.events] == ["reserve", "discard"]


def test_the_scalar_upload_is_in_the_single_charge_even_when_the_colours_alone_would_fit():
    scene = frame()
    colours_only = prepared_publication_bytes(scene.result_field, scene, 0)
    app, shown = app_for(colours_only)
    with pytest.raises(WorkingSetError):
        publish(app, scene)
    assert not shown


@pytest.mark.parametrize("case", ["hidden", "unprepared", "attributes", "software", "other view"])
def test_frames_that_need_more_keep_the_conservative_two_step_reservation(case):
    scene = frame(prepared=case != "unprepared", attributes=case != "attributes")
    app, shown = app_for(hidden={"x"} if case == "hidden" else None, backend="software" if case == "software" else "gpu",
                         mode="geometry" if case == "other view" else "results")
    from anyfem.presentation import retained_results
    fresh = frame()._prepared_result_batches
    with patch.object(retained_results, "prepare", lambda view, drawn: fresh), \
         patch.object(app, "_with_attributes", lambda drawn, **kwargs: drawn):
        publish(app, scene)
    reserved = app._live_result_access.reserved()
    if case == "software":
        assert reserved == [prepared_publication_bytes(scene.result_field, scene, 0)]
    else:
        assert len(reserved) == 2 and reserved[0] == prepared_publication_bytes(scene.result_field, scene, 0)
        assert reserved[1] == full_bytes(scene)
    assert shown == [scene]


@pytest.mark.parametrize("hidden_subset_scalars, charged_scalars", [(50, 50), (2, 6)])
def test_hidden_entities_are_charged_for_the_larger_of_the_visible_and_the_full_drawing(hidden_subset_scalars, charged_scalars):
    from anyfem.presentation import retained_results
    scene = frame()  # its complete drawing holds 6 scalars
    app, shown = app_for(hidden={"x"})
    subset = frame(scalars=hidden_subset_scalars)._prepared_result_batches
    with patch.object(retained_results, "prepare", lambda view, drawn: subset):
        publish(app, scene)
    reserved = app._live_result_access.reserved()
    assert len(reserved) == 2 and reserved[-1] == prepared_publication_bytes(scene.result_field, scene, 4 * charged_scalars)
    assert shown == [scene]


def test_an_error_while_showing_releases_the_single_reservation():
    app, shown = app_for()
    app.viewport.show = lambda scene: (_ for _ in ()).throw(RuntimeError("upload refused"))
    with pytest.raises(RuntimeError, match="upload refused"):
        publish(app, frame())
    assert [e[0] for e in app._live_result_access.events] == ["reserve", "discard"]
    assert app._persisted_geometry_key is None


def test_nothing_is_reused_between_calls():
    app, shown = app_for()
    first, second = frame(), frame(scalars=9)
    publish(app, first)
    publish(app, second)
    assert app._live_result_access.reserved() == [full_bytes(first), full_bytes(second, 9)]


def test_live_ledger_charges_and_releases_exactly_the_reserved_bytes():
    scene = frame()
    field = scene.result_field
    # Written out independently of LiveResultAccess: the field object, each mapping with every
    # key and value, the missing tuple, and the extra buffer bytes the workflow adds.
    expected = (sys.getsizeof(field)
                + sum(sys.getsizeof(m) + sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in m.items())
                      for m in (field.node_values, field.element_values))
                + sys.getsizeof(field.missing) + full_bytes(scene))
    live = LiveResultAccess(cache_bytes=expected, working_bytes=10**9)  # exactly enough
    app, shown = app_for()
    app._live_result_access = live
    publish(app, scene)
    assert live._pending_publication_bytes == 0 and live._publication_bytes == expected
    assert live._pane_publications == {"main": expected} and shown == [scene]
    tight = LiveResultAccess(cache_bytes=expected - 1, working_bytes=10**9)
    app, shown = app_for()
    app._live_result_access = tight
    with pytest.raises(WorkingSetError):
        publish(app, frame())
    assert not shown and tight._pending_publication_bytes == 0 and tight._publication_bytes == 0


class Sized(float):
    def __sizeof__(self):
        return 1000


def test_reservation_counts_each_key_then_value_exactly_as_before():
    values = {1: 2.5, 2: Sized(1.), 3 ** 40: "text"}
    field = Field("sx", "Pa", element_values=values, node_values={7: 1.})
    expected = (sys.getsizeof(field) + sum(sys.getsizeof(m) + sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in m.items())
                                           for m in (field.node_values, field.element_values))
                + sys.getsizeof(field.missing) + 11)
    live = LiveResultAccess(cache_bytes=10**9, working_bytes=10**9)
    assert live._reserve_publication(field, 11) == expected == live._pending_publication_bytes
    # A custom map keeps the generic path, and an error in an item is still raised.
    proxied = Field("sx", "Pa", element_values=MappingProxyType(dict(values)), node_values={})
    assert live._reserve_publication(proxied, 0) > 0

    class Bad:
        def __sizeof__(self):
            raise ZeroDivisionError("size")

    with pytest.raises(ZeroDivisionError):
        live._reserve_publication(Field("sx", "Pa", element_values={1: Bad()}), 0)


def test_the_ceilings_are_unchanged_for_the_candidate():
    field = Field("sx", "Pa", element_values={i: float(i) for i in range(100)})
    required = LiveResultAccess(cache_bytes=10**9, working_bytes=10**9)._reserve_publication(field, 0)
    with pytest.raises(WorkingSetError, match="conversion"):
        LiveResultAccess(cache_bytes=10**9, working_bytes=required * 2 - 1)._reserve_publication(field, 0)
    with pytest.raises(WorkingSetError, match="cache ceiling"):
        LiveResultAccess(cache_bytes=required - 1, working_bytes=10**9)._reserve_publication(field, 0)
