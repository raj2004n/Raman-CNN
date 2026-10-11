"""The package's logging setup and the stdout handler it installs."""

from __future__ import annotations

import logging
import sys

#: The logger every module in the package logs under, and the one ``configure`` sets up.
#: Setting the level here rather than on the root is what keeps the package's output a
#: property of the package.
LOGGER_NAME = "src"

#: The record's message and nothing else. The modules log whole sentences, so a level, a
#: timestamp and a logger name would all be noise in a terminal run.
FORMAT = "%(message)s"

#: Marks the handler ``configure`` installed, so a second call can tell it apart from a
#: handler a caller added and leave that one alone.
_HANDLER_MARKER = "_src_stream_handler"


class _StdoutHandler(logging.StreamHandler):
    """A handler that writes to whatever sys.stdout is when it emits a record.

    The stream is looked up per record rather than held from construction, so the log
    follows a replacement of sys.stdout made after the handler was built.
    """

    def emit(self, record):
        """Writes one record to the sys.stdout of the moment, not of construction."""
        self.stream = sys.stdout
        super().emit(record)


def configure(level=logging.INFO):
    """Attaches one stdout handler to the src logger and sets its level.

    A handler it installed on an earlier call is recognised and not added twice, and a
    handler added by somebody else is left in place.

    Args:
        level (int, optional): The level the package logs at. Defaults to logging.INFO.

    Returns:
        logging.Logger: The src logger, configured.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)

    if not any(getattr(handler, _HANDLER_MARKER, False) for handler in logger.handlers):
        handler = _StdoutHandler()
        handler.setFormatter(logging.Formatter(FORMAT))
        setattr(handler, _HANDLER_MARKER, True)
        logger.addHandler(handler)

    return logger
