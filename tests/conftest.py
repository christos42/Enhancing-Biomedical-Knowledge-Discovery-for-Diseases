"""Fixtures shared by the three test suites."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def run_script(monkeypatch, tmp_path):
    """Run a script like ``python <script> <args>``, from an empty folder.

    Returns the script's global variables.
    """
    monkeypatch.chdir(tmp_path)

    def run(script, *args):
        path = ROOT / script
        # The experiments reuse these module names
        for name in ("dataloader", "main", "models"):
            sys.modules.pop(name, None)
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", [str(path), *map(str, args)])
            patch.syspath_prepend(path.parent)
            return runpy.run_path(str(path), run_name="__main__")

    return run
