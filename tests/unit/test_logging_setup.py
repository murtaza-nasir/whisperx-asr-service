"""One handler and one format for app, uvicorn, ML libraries and warnings.

``LOG_LEVEL`` (default INFO) drives the root and ``app`` levels; the ML
libraries keep an INFO floor. Global logging/warnings state is restored
after every test.
"""

import logging
import pathlib
import re
import time
import warnings

import pytest

from app import logging_setup, watchdog

ROOT = pathlib.Path(__file__).resolve().parents[2]
NAMES = (logging_setup.ML_LOGGERS + logging_setup.UVICORN_LOGGERS
         + ("app", "whisperx.alignment"))


@pytest.fixture(autouse=True)
def preserve_logging_state():
    root = logging.getLogger()
    saved = {
        "root_handlers": list(root.handlers),
        "root_level": root.level,
        "filters": list(warnings.filters),
        "showwarning": warnings.showwarning,
        "loggers": {
            name: (list(logging.getLogger(name).handlers),
                   logging.getLogger(name).level,
                   logging.getLogger(name).propagate)
            for name in NAMES
        },
    }
    yield
    logging.captureWarnings(False)
    warnings.filters = saved["filters"]
    warnings.showwarning = saved["showwarning"]
    root.handlers = saved["root_handlers"]
    root.setLevel(saved["root_level"])
    for name, (handlers, level, propagate) in saved["loggers"].items():
        logger = logging.getLogger(name)
        logger.handlers = handlers
        logger.setLevel(level)
        logger.propagate = propagate


def app_handlers():
    return [h for h in logging.getLogger().handlers
            if getattr(h, logging_setup._HANDLER_TAG, False)]


def output_handlers(logger):
    return [h for h in logger.handlers if not isinstance(h, logging.NullHandler)]


def test_default_level_is_info_without_env(monkeypatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    assert logging_setup.setup_logging() == logging.INFO
    assert logging.getLogger().level == logging.INFO
    assert logging.getLogger("app").level == logging.INFO
    (handler,) = app_handlers()
    assert handler.formatter._fmt == logging_setup.LOG_FORMAT
    # No datefmt: the default asctime rendering is what carries milliseconds.
    assert handler.formatter.datefmt is None


def test_log_level_env_drives_root_and_app(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    assert logging_setup.setup_logging() == logging.DEBUG
    assert logging.getLogger().level == logging.DEBUG
    assert logging.getLogger("app").level == logging.DEBUG


def test_ml_loggers_keep_an_info_floor(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    logging_setup.setup_logging()
    for name in logging_setup.ML_LOGGERS:
        logger = logging.getLogger(name)
        assert logger.level == logging.INFO, name
        assert output_handlers(logger) == [], name
        assert logger.propagate is True, name


def test_ml_loggers_follow_a_higher_configured_level(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    logging_setup.setup_logging()
    for name in logging_setup.ML_LOGGERS:
        assert logging.getLogger(name).level == logging.WARNING, name


def test_uvicorn_loggers_propagate_without_handlers(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    logging.getLogger("uvicorn.error").addHandler(logging.NullHandler())
    logging_setup.setup_logging()
    for name in logging_setup.UVICORN_LOGGERS:
        logger = logging.getLogger(name)
        assert logger.handlers == [], name
        assert logger.level == logging.NOTSET, name
        assert logger.propagate is True, name


def test_setup_is_idempotent():
    logging_setup.setup_logging(logging.INFO)
    logging_setup.setup_logging(logging.INFO)
    assert len(app_handlers()) == 1


def test_invalid_log_level_falls_back_to_info_with_a_warning(monkeypatch, caplog):
    monkeypatch.setenv("LOG_LEVEL", "LOUD")
    with caplog.at_level(logging.WARNING, logger="app.logging_setup"):
        assert logging_setup.setup_logging() == logging.INFO
    assert "Invalid LOG_LEVEL" in caplog.text


@pytest.mark.parametrize("raw,expected", [
    ("debug", logging.DEBUG),
    ("WARN", logging.WARNING),
    (" error ", logging.ERROR),
    ("10", 10),
    ("", logging.INFO),
])
def test_resolve_level_accepts_names_and_numbers(raw, expected):
    assert logging_setup.resolve_level(raw) == expected


@pytest.mark.parametrize("raw", ["LOUD", "-1", "0", "99", True])
def test_resolve_level_rejects_garbage(raw):
    with pytest.raises(ValueError):
        logging_setup.resolve_level(raw)


def test_format_renders_milliseconds():
    formatter = logging.Formatter(logging_setup.LOG_FORMAT)
    record = logging.LogRecord("app.main", logging.INFO, __file__, 1,
                               "hello", (), None)
    record.created = time.time()
    record.msecs = record.created * 1000 % 1000
    assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - "
                     r"app\.main - INFO - hello", formatter.format(record))


def test_warnings_are_captured_into_logging(caplog):
    logging_setup.setup_logging(logging.INFO)
    warnings.simplefilter("always")
    with caplog.at_level(logging.WARNING, logger="py.warnings"):
        warnings.warn("captured-warning-123", UserWarning, stacklevel=2)
    assert any(r.name == "py.warnings" and "captured-warning-123" in r.getMessage()
               for r in caplog.records)


def test_watchdog_log_goes_through_logging(caplog):
    logging_setup.setup_logging(logging.INFO)
    with caplog.at_level(logging.INFO, logger="app.watchdog"):
        watchdog._log("watchdog-message-456")
        watchdog._log("watchdog-failure-789", logging.WARNING)
    by_level = {r.levelno: r.getMessage() for r in caplog.records}
    assert by_level[logging.INFO] == "watchdog-message-456"
    assert by_level[logging.WARNING] == "watchdog-failure-789"


def test_uvicorn_log_config_matches_the_shipped_file():
    config = logging_setup.uvicorn_log_config()
    assert config["version"] == 1
    assert config["disable_existing_loggers"] is False
    assert set(config["loggers"]) == set(logging_setup.UVICORN_LOGGERS)
    for entry in config["loggers"].values():
        assert entry == {"propagate": True}


def test_every_simple_mode_launch_uses_the_uvicorn_log_config():
    # Absolute path in the entrypoint: a relative one breaks under a
    # different WORKDIR even though the app still imports.
    assert "--log-config /workspace/app/uvicorn_log_config.json" in (ROOT / "entrypoint.sh").read_text()
    assert "uvicorn_log_config.json" in (ROOT / "tests/e2e/stub_server.py").read_text()
    assert "log_config=str(uvicorn_log_config_path())" in (ROOT / "app/main.py").read_text()


def test_ml_subloggers_are_repointed_too():
    sub = logging.getLogger("whisperx.alignment")
    sub.addHandler(logging.NullHandler())
    sub.setLevel(logging.DEBUG)
    logging_setup.setup_logging(logging.DEBUG)
    assert sub.handlers == []
    assert sub.level == logging.INFO
    assert sub.propagate is True


@pytest.mark.parametrize("level", [logging.DEBUG, logging.WARNING])
def test_uvicorn_dictconfig_preserves_the_root_handler(level):
    """Uvicorn applies its log_config after the app import (CLI path); the
    shipped config must leave our single root handler in place and let the
    uvicorn loggers inherit the configured level."""
    import logging.config

    logging_setup.setup_logging(level)
    logging.config.dictConfig(logging_setup.uvicorn_log_config())
    assert len(app_handlers()) == 1
    assert logging.getLogger("uvicorn.error").getEffectiveLevel() == level
    assert logging.getLogger("uvicorn.access").getEffectiveLevel() == level


def test_whisperx_does_not_install_its_own_handler():
    """whisperx.log_utils.get_logger() configures its own stdout handler when
    the "whisperx" logger has none, at the first model load."""
    logging_setup.setup_logging(logging.WARNING)
    assert logging.getLogger("whisperx").handlers


def test_handlers_added_by_library_imports_are_removed():
    """lightning/__init__.py adds a console handler and sets INFO on import."""
    logging_setup.setup_logging(logging.WARNING)
    lightning = logging.getLogger("lightning")
    lightning.addHandler(logging.StreamHandler())
    lightning.setLevel(logging.INFO)
    logging_setup.route_library_loggers()
    assert output_handlers(lightning) == []
    assert lightning.level == logging.WARNING
    assert len(app_handlers()) == 1


def test_the_app_routes_the_library_loggers_after_its_imports():
    source = (ROOT / "app/main.py").read_text()
    assert source.index("\nroute_library_loggers()") > source.index("from app.pipeline import")
