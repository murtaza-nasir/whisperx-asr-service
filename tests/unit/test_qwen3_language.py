"""The requested language on the qwen3 backend.

The language tables are a copy of the ones in transformers, which is not
installed for the unit tests. `resolve_language` is left out on purpose: it is
no longer in this module in current transformers releases.
"""

import logging
import sys
import types

import numpy as np
import pytest

from app import qwen3_backend

PROCESSING = "transformers.models.qwen3_asr.processing_qwen3_asr"


@pytest.fixture
def tables(monkeypatch):
    names = PROCESSING.split(".")
    for i in range(1, len(names) + 1):
        name = ".".join(names[:i])
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    module = sys.modules[PROCESSING]
    module.LANGUAGE_CODE_TO_NAME = {
        "zh": "Chinese", "en": "English", "nl": "Dutch",
        "ja": "Japanese", "ko": "Korean", "de": "German",
    }
    module.FORCED_ALIGNER_LANGUAGES = {
        "Chinese", "English", "Japanese", "Korean", "German",
    }
    return module


@pytest.fixture
def packages(monkeypatch):
    installed = set()
    monkeypatch.setattr(
        qwen3_backend.importlib.util, "find_spec",
        lambda name: object() if name in installed else None,
    )
    return installed


@pytest.mark.parametrize("given, name", [
    ("nl", "Dutch"), ("NL", "Dutch"), ("Dutch", "Dutch"), ("dutch", "Dutch"),
    ("zh", "Chinese"), ("zz", None), ("", None), (None, None),
])
def test_code_or_name_gives_the_full_name(tables, given, name):
    assert qwen3_backend._language_name(given) == name


def test_a_missing_language_table_is_logged(tables, monkeypatch, caplog):
    monkeypatch.delattr(tables, "LANGUAGE_CODE_TO_NAME")
    with caplog.at_level(logging.WARNING):
        assert qwen3_backend._language_name("nl") is None
    assert "language list could not be loaded" in caplog.text


@pytest.mark.parametrize("given, name", [
    ("German", "German"), ("zh", "Chinese"),
    # In the ASR list, but refused by the aligner.
    ("Dutch", "English"),
    # Refused without nagisa and soynlp.
    ("Japanese", "English"), ("Korean", "English"),
    (None, "English"), ("zz", "English"),
])
def test_only_accepted_languages_are_given_to_the_aligner(tables, packages, given, name):
    assert qwen3_backend._aligner_language(given) == name


@pytest.mark.parametrize("name, package", [("Japanese", "nagisa"), ("Korean", "soynlp")])
def test_the_word_splitting_package_is_used_when_installed(tables, packages, name, package):
    packages.add(package)
    assert qwen3_backend._aligner_language(name) == name


def test_an_unsupported_language_is_logged(tables, monkeypatch, caplog):
    monkeypatch.setattr(qwen3_backend, "_load_asr", lambda: (None, None))
    with caplog.at_level(logging.WARNING):
        result = qwen3_backend.transcribe(np.zeros(0, dtype=np.float32), language="zz")
    assert "'zz' is not supported by Qwen3-ASR" in caplog.text
    assert result._asr_backend == "qwen3"
    assert result._language_name is None
    assert result.payload == {"segments": [], "language": "zz"}
    assert "_asr_backend" not in result.payload
    assert "_language_name" not in result.payload
