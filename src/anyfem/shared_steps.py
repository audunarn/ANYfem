"""Helper processes for the first intersection calculation of a large model.

The steps of the calculation do not depend on each other within a stage, so processes can divide them
(``anygeometry.share_intersection_steps``).  The calculating worker starts the helpers, hands out steps and calculates steps
itself; then the ordinary plan runs and finds them in its store.  A helper that is late, fails or is killed costs time only:
what is missing is calculated by the plan.

Helpers are children of a worker whose whole process tree the application owns (``in_contained_worker``); they end with it.
Only one thread of the worker writes to a helper, and only as the answer to its question.
"""
from __future__ import annotations

import multiprocessing
import os
import threading
import time
from collections import deque
from dataclasses import replace
from multiprocessing.connection import wait

from anygeometry.errors import GeometryError

WORTH_SECONDS = 5.                              # of the first stage, as estimated; the flat plates of a 60 m barge take 2.4
HELPERS = 3
BATCH_SECONDS = .1                              # so much work is handed out at a time
SEND_SECONDS = 1.                               # and so often a helper gives its results
STAGES = ("crossings", "arrangements")
_TROUBLE = (GeometryError, OSError, EOFError, MemoryError, ValueError)


def helpers_for(costs) -> int:
    """How many helpers these steps are worth on this computer; most of it is left to the user."""
    return min(HELPERS, (os.cpu_count() or 1) // 4) if sum(costs.values()) >= WORTH_SECONDS else 0


def calculate_steps(geometry, operands, policy, store) -> int:
    """Fill ``store`` with the steps of a plan that is about to be made, if helpers are worth it; how many were new.

    Nothing is raised for a model that is refused or a calculation that is cancelled: the plan says that itself."""
    import anygeometry
    from .job_process import in_contained_worker
    share_steps = getattr(anygeometry, "share_intersection_steps", None)
    if share_steps is None or not in_contained_worker():
        return 0
    before, team = len(store), _Team(geometry, operands, policy, store)
    try:
        for stage in STAGES:
            share_steps(geometry, operands, policy=policy, reuse=store, stage=stage, share=team.share)
            if not team.started:
                break
    except _TROUBLE:
        pass
    finally:
        team.close()
    return max(0, len(store) - before)


class _Team:
    """The calculating worker's side: the helpers, the steps that nobody has taken, and the results that came in."""

    def __init__(self, geometry, operands, policy, store):
        self._work = geometry, operands, policy
        self._store = store
        self._cancelled = getattr(policy, "cancellation_check", None) or (lambda: False)
        self._lock = threading.Lock()           # for everything below
        self._stage = -1
        self._left = deque()                    # (key, seconds), the longest first
        self._helpers = {}                      # connection -> process
        self._owing = set()                     # connections with steps whose results have not come
        self._early = []                        # questions about a stage that has not begun
        self._results = deque()
        self._steps = b""                       # the store at the beginning of the second stage
        self.started = False

    def share(self, costs):
        """For ``share_intersection_steps``: this process's own steps, one by one."""
        if not self._begin(costs):
            return
        while True:
            self._merge()
            with self._lock:
                key = self._left.popleft()[0] if self._left else None
            if key is None:
                break
            yield key
        while not self._cancelled():
            with self._lock:
                waiting = bool(self._owing)
            self._merge()
            if not waiting:
                return
            time.sleep(.01)

    def _begin(self, costs):
        if not self.started:
            if not (count := helpers_for(costs)):
                return False
            self._start(count)
        steps = self._store.to_bytes() if self._stage == 0 else b""
        with self._lock:
            self._stage += 1
            self._steps = steps
            self._left = deque(sorted(costs.items(), key=lambda item: -item[1]))
            early, self._early = self._early, []
            for connection, question in early:
                try:
                    self._answer(connection, question)
                except OSError:                 # it ended while it waited; the listening thread notices that too
                    pass
        return True

    def _start(self, count):
        from anygeometry.model_transport import capture_model_transfer
        geometry, operands, policy = self._work
        if hasattr(policy, "cancellation_check"):
            policy = replace(policy, cancellation_check=None)
        work = {"model": capture_model_transfer(geometry), "operands": [(item.kind, item.id) for item in operands],
                "policy": policy, "steps": self._store.to_bytes()}
        context = multiprocessing.get_context("spawn")
        self.started = True
        for number in range(count):
            here, there = context.Pipe()
            process = context.Process(target=_help, args=(there,), daemon=True, name=f"anyfem-intersections-{number}")
            process.start()
            there.close()
            self._helpers[here] = process
        threading.Thread(target=self._serve, args=(work, dict(self._helpers)), daemon=True,
                         name="anyfem-intersection-helpers").start()

    def _serve(self, work, helpers):
        """The thread that listens to the helpers until all are gone."""
        open_ones = set(helpers)
        while open_ones:
            for connection in wait(list(open_ones)):
                try:
                    question = connection.recv()
                    with self._lock:
                        if question[0] == "work":
                            connection.send(work)
                        else:
                            self._answer(connection, question)
                except Exception:               # it ended, or was ended; its steps are left to the plan
                    with self._lock:
                        self._owing.discard(connection)
                    open_ones.discard(connection)
                    connection.close()

    def _answer(self, connection, question):
        kind, stage, results = question
        if results is not None:
            self._results.append(results)
        if kind == "done":
            self._owing.discard(connection)
        elif stage > self._stage:
            self._early.append((connection, question[:2] + (None,)))
        elif kind == "steps":
            connection.send(self._steps)
        else:
            keys, seconds = [], 0.
            while stage == self._stage and self._left and seconds < BATCH_SECONDS:
                key, cost = self._left.popleft()
                keys.append(key)
                seconds += cost
            if keys:
                self._owing.add(connection)
            connection.send(keys)

    def _merge(self):
        while self._results:
            try:
                self._store.merge(self._results.popleft())
            except _TROUBLE:
                pass

    def close(self):
        """End the helpers; they have nothing that is still needed."""
        for process in self._helpers.values():
            process.kill()
        for process in self._helpers.values():
            process.join(10.)


def _help(connection):
    """A helper process."""
    from .job_process import _lower_priority
    _lower_priority()
    try:
        _calculate(connection)
    except (EOFError, OSError):                 # the calculation is over
        pass


def _calculate(connection):
    from anygeometry import IntersectionReuse, share_intersection_steps
    from anygeometry.model_transport import restore_model_transfer

    def ask(*question):
        connection.send(question)
        return connection.recv()

    work = ask("work", 0, None)
    geometry, store = restore_model_transfer(work["model"]), IntersectionReuse.from_bytes(work["steps"])
    for stage, name in enumerate(STAGES):
        if stage:
            store.merge(ask("steps", stage, None))

        def share(costs):
            sent = time.monotonic()
            while True:
                results = None
                if time.monotonic() - sent >= SEND_SECONDS:
                    results, sent = store.take_new(), time.monotonic()
                keys = ask("keys", stage, results)
                if not keys:
                    connection.send(("done", stage, store.take_new()))
                    return
                yield from keys
        share_intersection_steps(geometry, work["operands"], policy=work["policy"], reuse=store, stage=name, share=share)
