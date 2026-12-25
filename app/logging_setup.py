"""Single logging configuration for the simple (uvicorn) mode.

Every Python logger the service launches itself with - ``app`` modules,
uvicorn, the ``whisperx``/``pyannote`` libraries and Python ``warnings`` -
ends up on one handler on the root logger, with one format. The level comes
from ``LOG_LEVEL`` (default ``INFO``); the ML libraries keep a floor of
``INFO`` so a ``DEBUG`` request does not flood the log with third-party
verbosity that this repo cannot control.

Not covered here: shell echoes in ``entrypoint.sh`` that run before Python
starts, Ray's own binaries and, for now, Ray Serve mode
(``app/serve_app.py`` / ``app/serve_deployments.py``), which needs its own
variant that does not fight ``ray.serve`` handlers.
"""

import json
import logging
import os
import sys
from pathlib import Path

# No datefmt on purpose: the default asctime rendering appends milliseconds
# (",123") on every supported Python, while a strftime datefmt drops them.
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

    Raises ``ValueError`` for anything that is not a known level name or a
    number in the range ``logging`` accepts.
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
    """Logging config for uvicorn: its loggers propagate to the root handler
    installed by :func:`setup_logging` instead of printing uvicorn's own
    ``INFO: ...`` lines. Loaded from the JSON file the container entrypoint
    passes with ``--log-config``, so both launch paths share one definition.
    Launch paths pass the file path, not this dict: in uvicorn 0.54 the
    path branch applies the JSON verbatim, while the dict branch expects
    its own formatter entries when ``use_colors`` is a bool.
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

    Lightning adds a console handler and sets its own level when it is
    imported, so this is called again after the imports of the app.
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

    # whisperx installs its own handler and format when its logger has no
    # handler, so it is given one without output.
    logging.getLogger("whisperx").addHandler(logging.NullHandler())


def setup_logging(level=None) -> int:
    """Install the single root handler and re-point third-party loggers.

    Idempotent: calling it again replaces the handler installed by the
    previous call instead of stacking another one. Returns the resolved
    level. An invalid ``LOG_LEVEL`` falls back to ``INFO`` with a warning.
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
