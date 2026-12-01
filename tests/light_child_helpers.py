"""Module-level job functions for tests/test_shell_axes_light_child.py (importable by spawned workers)."""

from __future__ import annotations

import os
import sys


def import_report(*, project=None, progress=None, cancellation_token=None):
    """How this worker imported the solver."""

    import anyfesolver

    return {
        "light": anyfesolver._LIGHT_IMPORT,
        "env": os.environ.get("ANYFESOLVER_LIGHT_IMPORT"),
        "modules": sum(name.startswith("anyfesolver.") for name in sys.modules),
    }


def import_unaudited(*, project=None, progress=None, cancellation_token=None):
    """Asks for a solver module whose import-time guard lives in another module."""

    import anyfesolver.prepared_static  # noqa: F401

    return "imported"


def child_without_token(*, project=None, progress=None, cancellation_token=None):
    return "ran"


def _token():
    from anyfem.post.shell_axes_parallel import _ChildToken

    return _ChildToken()


# like the shell-axes child: the job brings its own token, so the worker never
# imports anyfem.jobs (whose token comes from the full solver import)
import_report.cancellation_token_factory = _token
import_unaudited.cancellation_token_factory = _token


class _LongNamed(Exception):
    remote_type = "X" * 65536


def _refuse_on_load():
    raise _LongNamed("refused while loading")


class UnloadableJob:
    """Pickles fine, fails while the worker unpickles it (before the handshake)."""

    def __reduce__(self):
        return (_refuse_on_load, ())

    def __call__(self, **kwargs):  # pragma: no cover - never reached
        return None
