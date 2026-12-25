"""Logging configuration for the simple (uvicorn) mode.

The records of the ``app`` modules, uvicorn, ``whisperx``, ``pyannote``,
Lightning and Python ``warnings`` are written by one handler on the root
logger, in one format. The level is set with ``LOG_LEVEL`` (default ``INFO``).
For the ML libraries, the level is never below ``INFO``, because their
``DEBUG`` output is very long.

Not included: the ``echo`` lines in ``entrypoint.sh``, the output of the Ray
binaries, and Ray Serve mode (``app/serve_app.py`` and
``app/serve_deployments.py``), where handlers are installed by ``ray.serve``.
"""

import json
import logging
import os
import sys
from pathlib import Path

# Without a datefmt, the time includes milliseconds (",123").
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

ML_LOGGERS = ("whisperx", "pyannote", "pytorch_lightning", "lightning")
UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access", "uvicorn.asgi")

_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
    "FATAL": logging.CRITICAL,
}

_HANDLER_TAG = "_whisperx_asr_app_handler"


def resolve_level(value=None) -> int:
    """Parse a level name (or ``LOG_LEVEL`` when ``value`` is None).

    Raises ``ValueError`` for an unknown name or a number outside 1-50.
    """
    if isinstance(value, bool):
        raise ValueError(f"unknown log level: {value!r}")
    if isinstance(value, int):
        level = value
    else:
        raw = os.getenv("LOG_LEVEL", "INFO") if value is None else str(value)
        raw = raw.strip()
        if not raw:
            return logging.INFO
        if raw.upper() in _LEVELS:
            return _LEVELS[raw.upper()]
        try:
            level = int(raw)
        except ValueError:
            raise ValueError(f"unknown log level: {raw!r}") from None
    if not 1 <= level <= 50:
        raise ValueError(f"log level out of range: {level}")
    return level


def uvicorn_log_config_path() -> Path:
    return Path(__file__).with_name("uvicorn_log_config.json")


def uvicorn_log_config() -> dict:
    """Logging config for uvicorn, in which its records are passed to the root
    handler of :func:`setup_logging`.

    Pass the path of the JSON file to uvicorn, and not this dict: with a dict,
    formatter entries are required in uvicorn 0.54 when ``use_colors`` is a
    bool.
    """
    return json.loads(uvicorn_log_config_path().read_text())


def _existing_loggers(prefixes) -> list:
    """The named loggers plus any existing sub-loggers under them."""
    names = set(prefixes)
    for name, obj in list(logging.Logger.manager.loggerDict.items()):
        if isinstance(obj, logging.Logger) and any(
                name == prefix or name.startswith(prefix + ".")
                for prefix in prefixes):
            names.add(name)
    return [logging.getLogger(name) for name in sorted(names)]


def route_library_loggers(level=None) -> None:
    """Send the uvicorn and ML library loggers to the root handler.

    A console handler and a level are set by Lightning when it is imported, so
    this is called again after the imports of the app.
    """
    if level is None:
        level = logging.getLogger().level

    for uvicorn_logger in _existing_loggers(UVICORN_LOGGERS):
        for existing in list(uvicorn_logger.handlers):
            uvicorn_logger.removeHandler(existing)
        uvicorn_logger.setLevel(logging.NOTSET)
        uvicorn_logger.propagate = True

    ml_level = max(level, logging.INFO)
    for ml_logger in _existing_loggers(ML_LOGGERS):
        for existing in list(ml_logger.handlers):
            ml_logger.removeHandler(existing)
        ml_logger.setLevel(ml_level)
        ml_logger.propagate = True

    # When the "whisperx" logger does not have a handler, one with another
    # format is installed by the library. A handler without output prevents it.
    logging.getLogger("whisperx").addHandler(logging.NullHandler())


def setup_logging(level=None) -> int:
    """Install the root handler and route the library loggers to it.

    When this is called again, the handler of the previous call is replaced.
    Returns the level. If ``LOG_LEVEL`` is invalid, ``INFO`` is used and a
    warning is logged.
    """
    invalid = None
    try:
        resolved = resolve_level(level)
    except ValueError:
        resolved = logging.INFO
        invalid = level if level is not None else os.getenv("LOG_LEVEL")

    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_TAG, False):
            root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    setattr(handler, _HANDLER_TAG, True)
    root.addHandler(handler)
    root.setLevel(resolved)
    logging.getLogger("app").setLevel(resolved)

    route_library_loggers(resolved)
    logging.captureWarnings(True)

    logger = logging.getLogger("app.logging_setup")
    if invalid is not None:
        logger.warning("Invalid LOG_LEVEL %r; using INFO", invalid)
    logger.debug("Logging configured at %s", logging.getLevelName(resolved))
    return resolved
