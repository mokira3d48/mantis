"""Test that warnings and errors reach the screen through loguru."""

import sys
import warnings

import pytest
from loguru import logger

from console import use_loguru


def test_warnings_and_errors_go_through_loguru(monkeypatch: pytest.MonkeyPatch) -> None:
    """After "use_loguru", a warning and an error become messages of loguru."""
    messages: list = []
    listener: int = logger.add(messages.append)
    error: ValueError = ValueError("a broken setting")

    # The former values are noted, so that they come back after the test.
    monkeypatch.setattr(warnings, "showwarning", warnings.showwarning)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    use_loguru()
    warnings.showwarning("an old habit", UserWarning, "module.py", 7)
    sys.excepthook(ValueError, error, None)
    sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
    logger.remove(listener)
    assert "UserWarning: an old habit (at module.py, line 7)" in messages[0]
    assert "ValueError: a broken setting" in messages[1]
    assert "stopped from the keyboard" in messages[2]
