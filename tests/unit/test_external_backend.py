"""External ASR backend settings: mode validation and the chunk warning.

app.external_backend reads its settings at import time, so each test imports
a fresh copy with the environment it needs. Chunking applies only in chat
mode: _chunks() is called solely by _transcribe_chat(), while the
transcriptions path sends one request for the whole audio.
"""

import importlib
import sys

import pytest

EXTERNAL_ENV = (
    "EXTERNAL_ASR_BASE_URL", "EXTERNAL_ASR_API_KEY", "EXTERNAL_ASR_MODEL",
    "EXTERNAL_ASR_MODE", "EXTERNAL_ASR_CHUNK_SECONDS",
    "EXTERNAL_ASR_TIMEOUT_SECONDS", "EXTERNAL_ASR_ALIGNER",
)


@pytest.fixture
def fresh_external(monkeypatch):
    """Import app.external_backend afresh with the given env."""
    def _load(**env):
        for key in EXTERNAL_ENV:
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        sys.modules.pop("app.external_backend", None)
        return importlib.import_module("app.external_backend")

    yield _load
    sys.modules.pop("app.external_backend", None)


@pytest.mark.parametrize("mode,expected", [
    ("transcriptions", "transcriptions"),
    ("chat", "chat"),
    ("CHAT", "chat"),
])
def test_recognised_modes_do_not_warn(fresh_external, caplog, mode, expected):
    caplog.set_level("WARNING")
    backend = fresh_external(EXTERNAL_ASR_MODE=mode)
    assert backend.MODE == expected
    assert backend.CHUNK_SECONDS == 300
    assert "EXTERNAL_ASR_MODE" not in caplog.text
    assert "EXTERNAL_ASR_CHUNK_SECONDS" not in caplog.text


def test_an_unknown_mode_warns_and_falls_back_to_transcriptions(fresh_external, caplog):
    caplog.set_level("WARNING")
    backend = fresh_external(EXTERNAL_ASR_MODE="bogus")
    assert backend.MODE == "transcriptions"
    assert "EXTERNAL_ASR_MODE='bogus'" in caplog.text
    assert "using transcriptions" in caplog.text


def test_a_non_default_chunk_warns_in_transcriptions_mode(fresh_external, caplog):
    caplog.set_level("WARNING")
    backend = fresh_external(
        EXTERNAL_ASR_MODE="transcriptions", EXTERNAL_ASR_CHUNK_SECONDS="60")
    assert backend.MODE == "transcriptions"
    assert backend.CHUNK_SECONDS == 60
    assert "EXTERNAL_ASR_CHUNK_SECONDS=60" in caplog.text
    assert "is used only with EXTERNAL_ASR_MODE=chat" in caplog.text


def test_a_non_default_chunk_does_not_warn_in_chat_mode(fresh_external, caplog):
    caplog.set_level("WARNING")
    backend = fresh_external(
        EXTERNAL_ASR_MODE="chat", EXTERNAL_ASR_CHUNK_SECONDS="60")
    assert backend.MODE == "chat"
    assert backend.CHUNK_SECONDS == 60
    assert "EXTERNAL_ASR_CHUNK_SECONDS" not in caplog.text


def test_the_default_chunk_does_not_warn_in_transcriptions_mode(fresh_external, caplog):
    # Compose always forwards the 300 default, so the comparison is on the
    # parsed value, not on whether the variable is present.
    caplog.set_level("WARNING")
    backend = fresh_external(
        EXTERNAL_ASR_MODE="transcriptions", EXTERNAL_ASR_CHUNK_SECONDS="300")
    assert backend.CHUNK_SECONDS == 300
    assert "EXTERNAL_ASR_CHUNK_SECONDS" not in caplog.text


def test_an_unknown_mode_with_a_non_default_chunk_warns_for_both(fresh_external, caplog):
    caplog.set_level("WARNING")
    backend = fresh_external(
        EXTERNAL_ASR_MODE="bogus", EXTERNAL_ASR_CHUNK_SECONDS="60")
    assert backend.MODE == "transcriptions"
    assert "EXTERNAL_ASR_MODE='bogus'" in caplog.text
    assert "EXTERNAL_ASR_CHUNK_SECONDS=60" in caplog.text
