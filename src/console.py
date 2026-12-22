"""Send what the program writes on the screen through loguru.

    logger.info(...)          ---+
    warnings of Python        ---+--->  loguru  --->  the screen
    errors which stop a run   ---+

    progress bars (tqdm)      ------------------>  the screen

Each command calls "use_loguru" once, just before it starts.
"""

import sys
import warnings

from loguru import logger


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


def use_loguru() -> None:
    """Make warnings and errors look like the other messages."""
    warnings.showwarning = log_warning
    sys.excepthook = log_error
