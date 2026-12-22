"""Test the pattern of the messages, on the screen and in the ".log" files."""

import re
import sys
import warnings
from pathlib import Path

import pytest
from loguru import logger

from console import log_to_file, use_loguru


def test_warnings_and_errors_go_through_loguru(monkeypatch: pytest.MonkeyPatch,
                                               capsys: pytest.CaptureFixture) -> None:
    """On the screen, a line starts with its level and the name of the module."""
    error: ValueError = ValueError("a broken setting")
    screen: int = 0
    shown: str = ""

    # The former values are noted, so that they come back after the test.
    monkeypatch.setattr(warnings, "showwarning", warnings.showwarning)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    screen = use_loguru()
    logger.info("hello")
    warnings.showwarning("an old habit", UserWarning, "module.py", 7)
    sys.excepthook(ValueError, error, None)
    sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
    logger.remove(screen)
    shown = capsys.readouterr().err
    assert "info    [test_console]: hello\n" in shown
    assert "warning [console]: UserWarning: an old habit (at module.py, line 7)" in shown
    assert "ValueError: a broken setting" in shown
    assert "stopped from the keyboard" in shown


def test_only_the_level_word_is_coloured(monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture) -> None:
    """Each level has its colour on a terminal, and the message keeps none."""
    blue, green, yellow, red = "\x1b[34m", "\x1b[32m", "\x1b[33m", "\x1b[31m"
    bold, plain = "\x1b[1m", "\x1b[0m"
    screen: int = 0
    shown: str = ""

    monkeypatch.setattr(warnings, "showwarning", warnings.showwarning)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    # The captured screen is not a terminal, so we say that it is one.
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    screen = use_loguru()
    logger.info("fine")
    logger.success("done")
    logger.warning("careful")
    logger.error("broken")
    logger.remove(screen)
    shown = capsys.readouterr().err
    # The spaces which align the modules come after the coloured word.
    assert all(f"{colour}{bold}{level}{plain}{gap} [test_console]: {text}\n" in shown
               for colour, level, gap, text in
               ((blue, "info", "   ", "fine"), (green, "success", "", "done"),
                (yellow, "warning", "", "careful"), (red, "error", "  ", "broken")))


def test_the_report_of_an_error_has_no_colour(monkeypatch: pytest.MonkeyPatch,
                                              capsys: pytest.CaptureFixture) -> None:
    """Only the word "critical" is coloured, not the lines which follow it."""
    screen: int = 0
    shown: str = ""

    monkeypatch.setattr(warnings, "showwarning", warnings.showwarning)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    screen = use_loguru()
    sys.excepthook(ValueError, ValueError("a broken setting"), None)
    logger.remove(screen)
    shown = capsys.readouterr().err
    assert "\x1b[" in shown.split("\n", 1)[0]
    assert "\x1b[" not in shown.split("\n", 1)[1]
    assert "ValueError: a broken setting" in shown


def test_a_log_file_is_dated_and_completed(tmp_path: Path) -> None:
    """In a file, each line starts with the date and the time, and nothing is erased."""
    path: Path = tmp_path / "run" / "train.log"
    message: str = ""
    record: int = 0

    for message in ("first", "second"):
        record = log_to_file(path)
        logger.info(message)
        logger.remove(record)
    assert re.fullmatch(
        r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d info    \[test_console\]: (first|second)\n){2}",
        path.read_text(encoding="utf-8"),
    )
