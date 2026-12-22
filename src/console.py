"""Choose how the messages of loguru look, on the screen and in ".log" files.

    on the screen       info    [checkpoint]: ...
                        success [train]: ...
    in a ".log" file    2026-12-22 18:02:11 info    [checkpoint]: ...

    Spaces follow the short words, so that every "[" starts in the same column.

    On a terminal the first word is coloured: "info" in blue, "success" in green,
    "warning" in yellow, "error" in red and "critical" on a red background. The
    text after this word has no colour. Files and pipes receive no colour at all.

    logger.info(...)          ---+                  +--> the screen
    warnings of Python        ---+--->  loguru  ----+
    errors which stop a run   ---+                  +--> the ".log" file

    progress bars (tqdm)      --------------------------> the screen only

Each command calls "use_loguru" once, just before it starts.
"""

import contextlib
import re
import sys
import warnings
from pathlib import Path

from loguru import logger
from tqdm import tqdm

# The hidden codes which give a colour to the text of a terminal.
COLOUR_CODE = re.compile(r"\x1b\[[0-9;]*m")

# The number of letters of "success" and "warning", to which shorter words are padded.
LEVEL_WIDTH = 7


def screen_pattern(record: dict) -> str:
    """Give the pattern of one message: its level, its module and its text."""
    # Loguru writes the levels in capital letters, so we make a small copy.
    record["extra"]["kind"] = record["level"].name.lower()
    # These spaces align the modules. They stay outside the colour of the level.
    record["extra"]["gap"] = " " * (LEVEL_WIDTH - len(record["extra"]["kind"]))
    return "<level>{extra[kind]}</level>{extra[gap]} [{module}]: {message}\n{exception}"


def file_pattern(record: dict) -> str:
    """Give the pattern of one line of a ".log" file, with its date and time."""
    return "{time:YYYY-MM-DD HH:mm:ss} " + screen_pattern(record)


def write_on_screen(message: str) -> None:
    """Write a message on the screen without breaking a progress bar.

    Only the first word keeps its colour. Loguru also paints the report of an
    error, so we remove the colours of all the lines after the first one.
    """
    first, end, rest = message.partition("\n")

    tqdm.write(first + end + COLOUR_CODE.sub("", rest), file=sys.stderr, end="")


def log_to_file(path: Path) -> int:
    """Also write every message in a ".log" file, and give the number of this sink.

    A file which already exists is completed, never erased.
    """
    return logger.add(path, format=file_pattern, encoding="utf-8")


def log_warning(message, category, filename, lineno, file=None, line=None) -> None:
    """Write with loguru a warning raised by Python or by a library.

    The parameters are those that Python gives to "warnings.showwarning".
    """
    logger.warning(f"{category.__name__}: {message} (at {filename}, line {lineno})")


def log_error(kind, error, trace) -> None:
    """Write with loguru the error which stops the program, and where it came from.

    The parameters are those that Python gives to "sys.excepthook".
    """
    if issubclass(kind, KeyboardInterrupt):
        logger.warning("The program was stopped from the keyboard.")
        return
    logger.opt(exception=(kind, error, trace)).critical("The program stops because of an error.")


def use_loguru() -> int:
    """Set the pattern and colours of the screen, and send warnings and errors to loguru.

    The result is the number of the screen sink.
    """
    warnings.showwarning = log_warning
    sys.excepthook = log_error
    # Loguru already paints "success" green, warnings yellow and errors red.
    logger.level("INFO", color="<blue><bold>")
    # The first sink of loguru, number 0, has its own long pattern.
    with contextlib.suppress(ValueError):
        logger.remove(0)
    return logger.add(write_on_screen, format=screen_pattern, colorize=sys.stderr.isatty())
