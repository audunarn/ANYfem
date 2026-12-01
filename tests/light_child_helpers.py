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
