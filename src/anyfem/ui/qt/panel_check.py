"""Buckling check of the plate panels of the active result.

The method belongs to the project.  What is shown is always named after the method that calculated it; when that is not the chosen one, or
the loads or the result are other ones now, it is marked as out of date and can be neither drawn nor exported.
"""
from __future__ import annotations

from html import escape
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout)

from ...application.panel_check import (MATERIAL_FACTOR, METHODS, KeptCheck, PanelCheckError, PanelCheckProgress,
                                          SetPanelCheckMethod, information_lines, load_choices, panel_rows, payload_of, rows_as_csv, shown_use,
                                          why_out_of_date)
from ...panel_check_methods import SEMI_ANALYTICAL
from .geometry_cleaner import DiagnosisWorker, _retain_worker, connect_worker_shutdown
from .table import ResultTable

HEADERS = ("Panel", "Plate", "Usage factor", "Governing check", "Load", "Method", "Remarks")
#: The filters of the table and what they let through.
SHOWN = {"All panels": lambda worst, refused, warnings: True, "Above 1": lambda worst, refused, warnings: worst is not None and worst.use > 1,
         "Refused": lambda worst, refused, warnings: refused is not None, "With warnings": lambda worst, refused, warnings: bool(warnings),
         "Not reliable": lambda worst, refused, warnings: worst is not None and worst.uncertain}


class PanelCheckWorker(DiagnosisWorker):
    """One check in a process of its own; ending it ends the check at once."""
    part_done = Signal(float, str)

    def __init__(self, solution, loads, method):
        super().__init__(None, None)
        self.solution, self.loads, self.method = solution, loads, method

    def _progress(self, value):
        if isinstance(value, PanelCheckProgress):       # the others are of the transfer itself
            self.part_done.emit(value.fraction, value.message)

    def _calculate(self, work=None):
        from ...job_process import run_in_worker_process
        from ...panel_check_worker import check_panels_of_result
        self.part_done.emit(0., "Handing over the result")
        payload, self.solution = payload_of(self.solution), None
        return run_in_worker_process(
            function=check_panels_of_result, kwargs={"payload": payload, "loads": self.loads, "method": self.method}, snapshot=None, project_override={},
            progress=self._progress, token=self.token, containment=True, on_tree=self._own_tree, terminate_on_cancel=True,
            worker_priority="background", work=work)


class PanelCheckDialog(QDialog):
    def __init__(self, panel):
        super().__init__(panel.window())
        self.panel, self.app = panel, panel.app
        self.setWindowTitle("Panel buckling")
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.resize(900, 720)
        self.worker = self._job = self._solution = None
        self._running = ()                      # what the worker calculates: job, method and loads
        self._choices, self._numbers, self._closed = (), (), False
        layout = QVBoxLayout(self)
        self.source = QLabel()
        self.source.setTextFormat(Qt.PlainText)             # names of the project are text
        layout.addWidget(self.source)
        form = QFormLayout()
        layout.addLayout(form)
        self.method = QComboBox()
        for key, text in METHODS.items():
            self.method.addItem(text, key)
        self.method.setToolTip("Saved with the project. A panel that the chosen method does not cover is refused; the other method is not used instead.")
        form.addRow("Method", self.method)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        form.addRow("", self.hint)
        self.loads = QListWidget()
        self.loads.setMaximumHeight(130)
        form.addRow("Loads", self.loads)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.run_button, self.cancel_button = QPushButton("Calculate"), QPushButton("Cancel")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        for widget in (self.run_button, self.cancel_button, self.bar):
            row.addWidget(widget)
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.title = QLabel()
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.shown = QComboBox()
        self.shown.addItems(list(SHOWN))
        self.draw_button, self.export_button = QPushButton("Show on the mesh"), QPushButton("Export CSV…")
        for widget in (QLabel("Show"), self.shown, self.draw_button, self.export_button):
            row.addWidget(widget)
        row.addStretch()
        self.table = ResultTable()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        layout.addWidget(self.table, 3)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setPlaceholderText("Choose a row to see every load of the panel.")
        layout.addWidget(self.details, 1)
        self.method.activated.connect(self._choose_method)
        self.loads.itemChanged.connect(lambda _item: self.refresh())
        self.run_button.clicked.connect(self.calculate)
        self.cancel_button.clicked.connect(self.cancel)
        self.shown.currentIndexChanged.connect(lambda _index: (self.sync(), self._fill()))
        self.draw_button.clicked.connect(self.draw)
        self.export_button.clicked.connect(self.export)
        self.table.selectionModel().currentRowChanged.connect(lambda now, _before: self._choose_row(now.row()))
        self._shown_run = self._was = None
        self._watch = QTimer(self)
        self._watch.setInterval(300)
        self._watch.timeout.connect(self.sync)
        self._watch.start()
        self.sync()

    # ------------------------------------------------------------------ what there is to check
    def _runs(self) -> dict:
        """The runs of the active result by method; they stay when this window is closed."""
        kept = vars(self.app).setdefault("_panel_check_runs", {})
        return kept.setdefault((str(self.app.project.document_id), self._job), {})

    def sync(self):
        """Follow the active result, the setting of the project and edits of the model."""
        if self._closed:
            return
        job, solution = self.app.active_job_id, self.app.solutions.get(self.app.active_job_id)
        if job != self._job or solution is not self._solution:
            if self._running and self._running[0] != job:
                self.cancel()
            self._job, self._solution, self._was = job, solution, None
            self._list_loads()
        now = (job, id(solution), self.app.project.panel_check_method, self.app.session.revision)
        if now != self._was:
            self._was = now
            if self._solution is not None and self._choices and load_choices(self._solution, self.app.project) != self._choices:
                self._list_loads()              # a combination was made, changed or removed
            self.refresh()

    def _list_loads(self):
        before = {self.loads.item(index).data(Qt.UserRole): self.loads.item(index).checkState() for index in range(self.loads.count())}
        self._choices = ()
        problem = "Solve a linear static analysis first. A result that was opened from a file cannot be checked: solve it again."
        if self._solution is not None:
            try:
                self._choices, problem = load_choices(self._solution, self.app.project), ""
            except PanelCheckError as error:
                problem = str(error)
        job = self.app.project.jobs.get(self._job)
        self.source.setText(problem or f"Result: {getattr(job, 'name', '') or self._job}")
        combinations = len(self._choices) > len(getattr(self._solution, "case_names", ()) or (None,))
        with QSignalBlocker(self.loads):
            self.loads.clear()
            for index, (name, factors) in enumerate(self._choices):
                combined = index >= len(factors)
                item = QListWidgetItem(name)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setData(Qt.UserRole, (self._job, name))
                item.setCheckState(before.get((self._job, name), Qt.Checked if combined or not combinations else Qt.Unchecked))
                self.loads.addItem(item)

    def _chosen_loads(self) -> tuple:
        return tuple(choice for index, choice in enumerate(self._choices) if self.loads.item(index).checkState() == Qt.Checked)

    # ------------------------------------------------------------------ the method
    def _choose_method(self, _index):
        method = self.method.currentData()
        if method != self.app.project.panel_check_method:
            try:
                self.app.workbench.execute(SetPanelCheckMethod(method), solver_affecting=False)
            except Exception as error:          # a project that is read only
                self.app.set_status(str(error), error=True)
        self.refresh()

    # ------------------------------------------------------------------ the calculation
    def calculate(self):
        loads = self._chosen_loads()
        if self.worker is not None or self._solution is None or not loads:
            return
        method = self.app.project.panel_check_method
        worker = self.worker = PanelCheckWorker(self._solution, loads, method)
        self._running = (self._job, method, loads)
        runs, project, job, solution = self._runs(), self.app.project, self._job, self._solution
        keep = lambda run: KeptCheck.of(run, project, job, solution)        # what it was started for, not what is active when it ends
        connect_worker_shutdown()
        worker.part_done.connect(lambda part, text, own=worker: self._progress(own, part, text))
        worker.completed.connect(lambda run, own=worker: self._finished(own, runs, keep(run)))
        worker.failed.connect(lambda text, own=worker: self._finished(own, runs, None, text))
        _retain_worker(worker)
        worker.start()
        self.refresh()

    def _progress(self, worker, part, text):
        if worker is self.worker and not self._closed:
            self.bar.setValue(round(1000 * part))
            self.status.setText(text)

    def _finished(self, worker, runs, kept, problem=""):
        if not self._closed:
            self.sync()                         # another job may have become the active one: that cancels this
        if worker is not self.worker:           # cancelled
            return
        self.worker, self._running = None, ()
        if kept is not None:
            runs[kept.run.method] = runs["last"] = kept
        if not self._closed:
            self.refresh()
            self.status.setText(f"The check failed: {problem}" if problem else f"Calculated in {kept.run.seconds:.0f} s")

    def cancel(self):
        worker, self.worker, self._running = self.worker, None, ()
        if worker is not None:
            worker.cancel()
            if not self._closed:
                self.refresh()
                self.status.setText("Cancelled")

    # ------------------------------------------------------------------ what is shown
    def _current(self):
        """``(KeptCheck, why it is out of date)``: the last check of the chosen method, else the last one at all."""
        runs = {} if self._job is None else self._runs()
        kept = runs.get(self.app.project.panel_check_method) or runs.get("last")
        if kept is None:
            return None, ""
        why = why_out_of_date(self.app, kept)
        if tuple(zip(kept.run.loads, kept.run.factors)) != self._chosen_loads():
            why.append("other loads or factors are chosen now")
        return kept, "; ".join(dict.fromkeys(why))

    def current_run(self):
        """``(run, why it is out of date)``."""
        kept, why = self._current()
        return None if kept is None else kept.run, why

    def _to_use(self, shown):
        """The check that the user sees, to draw or export it now; an error if it is out of date or the window shows another one."""
        if self._closed:                        # while a file was being chosen
            raise ValueError("the window of the panel check was closed")
        self.sync()                             # there may have been no look since the last change
        kept, why = self._current()
        if kept is None or why or kept.run is not shown:
            raise ValueError("the panel check is out of date: calculate it again")
        return kept

    def refresh(self):
        method = self.app.project.panel_check_method
        with QSignalBlocker(self.method):
            self.method.setCurrentIndex(self.method.findData(method))
        self.hint.setText("The usage factor is the stresses divided by those the panel can carry, with the pressure as it is. This can take minutes "
                          "for one panel." if method == SEMI_ANALYTICAL else "The usage factor is the value of the interaction formulas of the standard.")
        busy = self.worker is not None
        self.run_button.setEnabled(not busy and self._solution is not None and bool(self._chosen_loads()))
        self.cancel_button.setEnabled(busy)
        self.loads.setEnabled(not busy)
        self.bar.setVisible(busy)
        kept, why = self._current()
        run = self._shown_run = None if kept is None else kept.run
        if run is None:
            self.title.setText("Not calculated")
        else:
            above = sum(worst is not None and worst.use > 1 for worst in map(run.worst, range(len(run.results))))
            refused = sum(run.refused(number) is not None for number in range(len(run.results)))
            uncertain = sum(worst is not None and worst.uncertain for worst in map(run.worst, range(len(run.results))))
            text = (f"<b>{run.title}</b>, material factor {MATERIAL_FACTOR}: {len(run.results)} panels, {above} above 1, {refused} refused in "
                    f"one load or more{f', <b>{uncertain} NOT RELIABLE</b> (one row of 3-node triangles)' if uncertain else ''}; loads: {escape(run.load_names)}")
            self.title.setText(f"<span style='color:#c0392b'><b>OUT OF DATE</b>: {why}.</span><br>{text}" if why else text)
        self.table.setEnabled(run is not None and not why)
        current = run is not None and not why
        self.draw_button.setEnabled(current)
        self.export_button.setEnabled(current)
        drawn = ((getattr(self.app.viewport, "_scene", None) and self.app.viewport._scene.legend) or {}).get("check")
        if drawn is not None and not (current and drawn is kept):
            self.app.leave_panel_check()
        self._fill()

    def _fill(self):
        run, rows, numbers = self._shown_run, [], []
        if run is not None:
            wanted = SHOWN[self.shown.currentText()]
            both = {number: (run.worst(number), run.refused(number)) for number in range(len(run.results))}
            for number in sorted(both, key=lambda one: -both[one][0].use if both[one][0] is not None else float("inf")):
                (worst, refused), warnings = both[number], run.warnings(number)
                if not wanted(worst, refused, warnings):
                    continue
                remarks = [*(() if refused is None else (f"refused in {run.loads[refused.case]}: {'; '.join(refused.reasons)}",)),
                           *warnings, *(() if worst is None else (f"for information only, does not count: {text}" for text in information_lines(worst)))]
                numbers.append(number)
                rows.append((number, run.panels[number]["plate"], shown_use(None if worst is None else worst.use, worst is not None and worst.uncertain), "" if worst is None else worst.governs,
                             "" if worst is None else run.loads[worst.case], run.title, "; ".join(remarks)))
        self._numbers = tuple(numbers)
        self.table.show_rows(HEADERS, rows)
        self.details.clear()

    def _choose_row(self, row):
        shown = self._shown_run
        self.sync()
        if self._shown_run is shown and self.table.isEnabled():     # else the window has just changed, and the row with it
            self._explain(row)

    def _explain(self, row):
        run = self._shown_run
        if run is None or not 0 <= row < len(self._numbers):
            self.details.clear()
            return
        number = self._numbers[row]
        panel, lines = run.panels[number], []
        size = "" if panel["length"] is None else f", {panel['length']:.3f} x {panel['width']:.3f} m"
        thickness = "" if panel["thickness"] is None else f", {panel['thickness'] * 1e3:g} mm"
        lines.append(f"Panel {number} on plate {panel['plate']}{size}{thickness}. Method: {run.title}")
        for result in run.results[number]:
            lines += ["", f"{run.loads[result.case]}: {shown_use(result.use, result.uncertain)}   {result.governs}   {result.clause}   [{result.edition}]"]
            lines += [f"  {name}: {shown_use(value)}" for name, value in result.checks.items()]
            lines += [f"  for information only, does not count: {text}" for text in information_lines(result)]
            lines += [f"  refused: {text}" for text in result.reasons] + [f"  warning: {text}" for text in result.warnings]
            lines += [f"  note: {text}" for text in result.notes]
        self.details.setPlainText("\n".join(lines))

    # ------------------------------------------------------------------ picture and export
    def draw(self):
        shown = self._shown_run
        if shown is not None:
            self.app.guarded(lambda: self.app.show_panel_check(self._to_use(shown)))()

    def export(self):
        run = self._shown_run
        if run is None:
            return
        path, _kind = QFileDialog.getSaveFileName(self, "Export the panel check", f"panels-{run.method}.csv", "CSV (*.csv)")
        if path:
            self.app.guarded(lambda: self.write(path, run))()

    def write(self, path, run=None):
        from ..result_export import write_client_export
        run = self._to_use(run or self._shown_run).run
        write_client_export(Path(path), rows_as_csv(panel_rows(run)))
        self.app.set_status(f"Panel check ({run.title}) exported to {path}")

    def done(self, result):
        self._watch.stop()
        self.cancel()
        self._closed = True
        super().done(result)
