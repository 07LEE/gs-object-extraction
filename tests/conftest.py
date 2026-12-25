import os
import shutil
from pathlib import Path

import pytest

# Windows made by the tests remember into a folder of their own, not the user's settings. Qt reads
# XDG_CONFIG_HOME when it first looks for its settings, so this is set before any window is made, and
# the folder is emptied first so one run does not start with what the last one remembered.
_CONFIG = Path(__file__).resolve().parents[1] / ".pytest_cache" / "config"
shutil.rmtree(_CONFIG, ignore_errors=True)
os.environ["XDG_CONFIG_HOME"] = str(_CONFIG)


@pytest.fixture(autouse=True)
def yes_to_questions(monkeypatch):
    """No test can answer a modal question, so the window is told yes unless a test says otherwise."""
    try:
        from gs_object_extraction.app.window import MainWindow
    except ImportError:  # no PySide6: the window tests are skipped anyway
        return
    monkeypatch.setattr(MainWindow, "_confirm", lambda self, question: True)
