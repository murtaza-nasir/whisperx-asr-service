"""External ASR backend settings: mode validation and the chunk warning.

app.external_backend reads its settings at import time, so each test imports
a fresh copy with the environment it needs. Chunking applies only in chat
mode: _chunks() is called solely by _transcribe_chat(), while the
transcriptions path sends one request for the whole audio.
"""

import importlib
import sys

import numpy as np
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


# ---------------------------------------------------------------------------
# Provider word timestamps (EXTERNAL_ASR_ALIGNER=provider)
# ---------------------------------------------------------------------------

AUDIO_2S = np.zeros(32000, np.float32)
AUDIO_4S = np.zeros(64000, np.float32)


class FakeResponse:
    def __init__(self, payload=None, status_code=200, text=""):
        self._payload = payload or {}
        self.status_code = status_code
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def install_fake_post(monkeypatch, backend, responses):
    calls = []
    queue = list(responses)

    def fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        return queue.pop(0) if queue else responses[-1]

    monkeypatch.setattr(backend.requests, "post", fake_post)
    return calls


def load_backend(fresh_external, aligner="provider", **extra):
    return fresh_external(
        EXTERNAL_ASR_BASE_URL="http://provider.invalid/v1",
        EXTERNAL_ASR_MODEL="test-model",
        EXTERNAL_ASR_ALIGNER=aligner,
        **extra,
    )


WORDS = [
    {"word": "hello", "start": 0.0, "end": 0.5},
    {"word": "world", "start": 0.6, "end": 1.0},
]
SEGMENTS_PAYLOAD = {
    "segments": [{"start": 0.0, "end": 2.0, "text": "hello world"}],
    "words": WORDS,
    "language": "en",
}


@pytest.mark.parametrize("aligner,expected", [
    ("auto", "auto"), ("qwen", "qwen"), ("provider", "provider"), ("PROVIDER", "provider"),
])
def test_recognised_aligners_do_not_warn(fresh_external, caplog, aligner, expected):
    caplog.set_level("WARNING")
    backend = fresh_external(EXTERNAL_ASR_ALIGNER=aligner)
    assert backend.ALIGNER == expected
    assert "EXTERNAL_ASR_ALIGNER" not in caplog.text


def test_an_unknown_aligner_warns_and_falls_back_to_auto(fresh_external, caplog):
    caplog.set_level("WARNING")
    backend = fresh_external(EXTERNAL_ASR_ALIGNER="bogus")
    assert backend.ALIGNER == "auto"
    assert "EXTERNAL_ASR_ALIGNER='bogus'" in caplog.text
    assert "using auto" in caplog.text


def test_provider_words_are_not_requested_when_not_needed(fresh_external, monkeypatch):
    backend = load_backend(fresh_external)
    calls = install_fake_post(monkeypatch, backend, [FakeResponse(SEGMENTS_PAYLOAD)])
    result = backend.transcribe(AUDIO_2S, need_word_timestamps=False)
    assert "timestamp_granularities[]" not in calls[0]["data"]
    assert result._provider_words is False
    assert "words" not in result.payload["segments"][0]


@pytest.mark.parametrize("aligner", ["auto", "qwen"])
def test_other_aligners_never_request_provider_words(fresh_external, monkeypatch, aligner):
    backend = load_backend(fresh_external, aligner=aligner)
    calls = install_fake_post(monkeypatch, backend, [FakeResponse(SEGMENTS_PAYLOAD)])
    result = backend.transcribe(AUDIO_2S, need_word_timestamps=True)
    assert "timestamp_granularities[]" not in calls[0]["data"]
    assert result._provider_words is False
    assert result._qwen_align == (aligner == "qwen")


def test_top_level_provider_words_with_segments_are_used(fresh_external, monkeypatch):
    backend = load_backend(fresh_external)
    calls = install_fake_post(monkeypatch, backend, [FakeResponse(SEGMENTS_PAYLOAD)])
    result = backend.transcribe(AUDIO_2S, need_word_timestamps=True)
    assert calls[0]["data"]["timestamp_granularities[]"] == ["segment", "word"]
    assert result._provider_words is True
    assert result._qwen_align is False
    assert result.payload["word_segments"] == [
        {"word": "hello", "start": 0.0, "end": 0.5},
        {"word": "world", "start": 0.6, "end": 1.0},
    ]
    assert [w["word"] for w in result.payload["segments"][0]["words"]] == ["hello", "world"]
    assert set(result.payload) == {"language", "segments", "word_segments"}


def test_words_nested_in_segments_are_used(fresh_external, monkeypatch):
    backend = load_backend(fresh_external)
    payload = {
        "segments": [{
            "start": 0.0, "end": 2.0, "text": "hello world", "words": WORDS,
        }],
        "language": "en",
    }
    install_fake_post(monkeypatch, backend, [FakeResponse(payload)])
    result = backend.transcribe(AUDIO_2S, need_word_timestamps=True)
    assert result._provider_words is True
    assert [w["word"] for w in result.payload["word_segments"]] == ["hello", "world"]


def test_provider_words_without_segments_build_segments(fresh_external, monkeypatch):
    backend = load_backend(fresh_external)
    payload = {
        "segments": [],
        "text": "Hello there. Again now",
        "words": [
            {"word": "Hello", "start": 0.0, "end": 0.5},
            {"word": "there.", "start": 0.6, "end": 1.1},
            {"word": "Again", "start": 2.6, "end": 3.0},
            {"word": "now", "start": 3.1, "end": 3.5},
        ],
        "language": "en",
    }
    install_fake_post(monkeypatch, backend, [FakeResponse(payload)])
    result = backend.transcribe(AUDIO_4S, need_word_timestamps=True)
    assert result._provider_words is True
    assert result._segments_from_provider_words is True
    assert [s["text"] for s in result.payload["segments"]] == ["Hello there.", "Again now"]
    assert len(result.payload["word_segments"]) == 4


@pytest.mark.parametrize("bad_words", [
    [{"word": "late", "start": 1.0, "end": 0.5}],                       # end before start
    [{"word": "  ", "start": 0.0, "end": 0.5}],                         # empty word
    [{"word": "b", "start": 0.8, "end": 1.0},
     {"word": "a", "start": 0.2, "end": 0.4}],                          # out of order
    [{"word": "far", "start": 0.0, "end": 99.0}],                       # beyond the audio
    [{"word": "x", "start": "soon", "end": 1.0}],                       # non-numeric start
    [{"word": "ok", "start": 0.0, "end": 0.5},
     {"word": "bad", "start": 0.6, "end": 0.4}],                        # one invalid word
])
def test_invalid_provider_words_fall_back_to_local_alignment(
        fresh_external, monkeypatch, caplog, bad_words):
    caplog.set_level("WARNING")
    backend = load_backend(fresh_external)
    payload = dict(SEGMENTS_PAYLOAD, words=bad_words)
    install_fake_post(monkeypatch, backend, [FakeResponse(payload)])
    result = backend.transcribe(AUDIO_2S, need_word_timestamps=True)
    assert result._provider_words is False
    assert "words" not in result.payload["segments"][0]
    assert result.payload["segments"][0]["text"] == "hello world"
    assert "using local alignment" in caplog.text


def test_missing_provider_words_keep_the_text_only_fallback(fresh_external, monkeypatch):
    backend = load_backend(fresh_external)
    payload = {"segments": [], "text": "hello world", "language": "en"}
    install_fake_post(monkeypatch, backend, [FakeResponse(payload)])
    result = backend.transcribe(AUDIO_2S, need_word_timestamps=True)
    assert result._provider_words is False
    assert result._qwen_align is True
    assert result.payload["segments"] == [{"start": 0.0, "end": 2.0, "text": "hello world"}]
    assert set(result.payload) == {"segments", "language"}


def test_a_granularity_refusal_retries_with_word_only(fresh_external, monkeypatch):
    backend = load_backend(fresh_external)
    ok = FakeResponse({"segments": [], "text": "hello world", "words": WORDS})
    calls = install_fake_post(
        monkeypatch, backend, [FakeResponse({}, 400, "unknown granularity"), ok])
    result = backend.transcribe(AUDIO_2S, need_word_timestamps=True)
    assert len(calls) == 2
    assert calls[0]["data"]["timestamp_granularities[]"] == ["segment", "word"]
    assert calls[1]["data"]["timestamp_granularities[]"] == ["word"]
    # The WAV encoding is computed once and reused across attempts.
    assert calls[0]["files"]["file"][1] is calls[1]["files"]["file"][1]
    assert result._provider_words is True


def test_persistent_granularity_refusal_downgrades_to_plain_verbose(
        fresh_external, monkeypatch):
    backend = load_backend(fresh_external)
    plain = FakeResponse({
        "segments": [{"start": 0.0, "end": 2.0, "text": "hello world"}],
        "language": "en",
    })
    calls = install_fake_post(monkeypatch, backend, [
        FakeResponse({}, 422, "bad granularity"),
        FakeResponse({}, 422, "bad granularity"),
        plain,
    ])
    result = backend.transcribe(AUDIO_2S, need_word_timestamps=True)
    assert len(calls) == 3
    assert "timestamp_granularities[]" not in calls[2]["data"]
    assert result._provider_words is False
    assert result.payload["segments"][0]["text"] == "hello world"


def test_chat_mode_ignores_the_word_timestamp_signal(fresh_external, monkeypatch):
    backend = load_backend(fresh_external, EXTERNAL_ASR_MODE="chat")
    payload = {"choices": [{"message": {"content": "hello world"}}]}
    calls = install_fake_post(monkeypatch, backend, [FakeResponse(payload)])
    result = backend.transcribe(AUDIO_2S, need_word_timestamps=True)
    assert "timestamp_granularities" not in str(calls[0]["json"])
    assert result._qwen_align is True
    assert result._provider_words is False


TEXT = "Hello, Anna. That's a well-known idea, isn't it?"
BARE = ["hello", "Anna", "That's", "a", "well", "known", "idea", "isn't", "it"]
WRITTEN = ["Hello,", "Anna.", "That's", "a", "well-known", "idea,", "isn't", "it?"]


def timed(words):
    return [{"word": w, "start": i * 0.2, "end": i * 0.2 + 0.1} for i, w in enumerate(words)]


def provider_answer(fresh_external, monkeypatch, **payload):
    backend = load_backend(fresh_external)
    install_fake_post(monkeypatch, backend, [FakeResponse({"language": "en", **payload})])
    return backend.transcribe(AUDIO_4S, need_word_timestamps=True)


def test_the_punctuation_of_the_text_is_kept(fresh_external, monkeypatch):
    result = provider_answer(fresh_external, monkeypatch, text=TEXT, words=timed(BARE))
    assert [w["word"] for w in result.payload["word_segments"]] == WRITTEN
    assert " ".join(s["text"] for s in result.payload["segments"]) == TEXT
    known = result.payload["word_segments"][4]
    assert (known["start"], known["end"]) == (pytest.approx(0.8), pytest.approx(1.1))


def test_the_words_are_assigned_to_the_segments_of_their_text(fresh_external, monkeypatch):
    segments = [{"start": 0.0, "end": 0.3, "text": " Hello, Anna."},
                {"start": 0.3, "end": 4.0, "text": " That's a well-known idea, isn't it?"}]
    result = provider_answer(fresh_external, monkeypatch, segments=segments, words=timed(BARE))
    assert [[w["word"] for w in s["words"]] for s in result.payload["segments"]] == [WRITTEN[:2], WRITTEN[2:]]
    from app.qwen3_backend import resegment_by_speaker
    resegmented = resegment_by_speaker(result)
    assert " ".join(s["text"] for s in resegmented.payload["segments"]) == TEXT


@pytest.mark.parametrize("words", [BARE[:3], BARE[1:], BARE + ["more"], BARE[:4] + ["other"] + BARE[5:]])
def test_words_that_are_not_those_of_the_text_are_not_used(fresh_external, monkeypatch, caplog, words):
    result = provider_answer(fresh_external, monkeypatch, text=TEXT, words=timed(words))
    assert result._provider_words is False
    assert result.payload["segments"][0]["text"] == TEXT
    assert "incomplete" in caplog.text


@pytest.mark.parametrize("text, words, written", [
    ('He said, "yes" - 100%.', ["He", "said", "yes", "100"], ["He", "said,", '"yes" -', "100%."]),
    ("你好，世界。", list("你好世界"), ["你", "好，", "世", "界。"]),
    ("안녕하세요, 여러분!", ["안녕하세요", "여러분"], ["안녕하세요,", "여러분!"]),
    ("Straße é", ["STRASSE", "e\u0301"], ["Straße", "é"]),
    ("Hi there.", [" Hi", " there", "."], ["Hi", "there."]),
])
def test_words_in_other_notations(fresh_external, monkeypatch, text, words, written):
    result = provider_answer(fresh_external, monkeypatch, text=text, words=timed(words))
    assert [w["word"] for w in result.payload["word_segments"]] == written


def test_a_refused_request_for_word_timestamps_is_logged(fresh_external, monkeypatch, caplog):
    backend = load_backend(fresh_external)
    install_fake_post(monkeypatch, backend, [
        FakeResponse({}, 400, "unknown granularity"), FakeResponse(SEGMENTS_PAYLOAD)])
    backend.transcribe(AUDIO_2S, need_word_timestamps=True)
    assert "HTTP 400: unknown granularity" in caplog.text
