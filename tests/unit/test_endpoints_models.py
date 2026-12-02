"""The /asr and OpenAI endpoints resolve models the same way.

Audio decoding and the pipeline are faked, so no model is loaded.
"""

import io
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from test_model_selection import MODEL_ENV, _drop_app_modules


@pytest.fixture
def client_for(monkeypatch):
    def _make(**env):
        for key in MODEL_ENV:
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        _drop_app_modules()
        # app.main imports app.openai_compat last, so import the latter first:
        # otherwise app.main's own import binds the metrics/logging modules
        # before this fixture's monkeypatch/env setup, and the two module
        # objects diverge from the ones patched below.
        import app.openai_compat as oc
        import app.main as main
        import app.audio_io as audio_io

        async def fake_decode(src, dst):
            np.zeros(16000, dtype=np.int16).tofile(dst)
            return 1.0

        monkeypatch.setattr(audio_io, "decode_to_pcm", fake_decode)
        seen = {}

        def fake_pipeline(audio, model_name=None, **kwargs):
            seen["asr"] = model_name
            return {"language": "en", "segments": [], "word_segments": []}, None

        def fake_transcribe_and_align(audio, model, *args, **kwargs):
            seen["openai"] = model
            # _run_transcribe_and_align(audio, model, language, task,
            # need_word_timestamps): audio arrives as a keyword.
            positional = dict(zip(("language", "task", "need_word_timestamps"), args))
            seen["need_word_timestamps"] = positional.get("need_word_timestamps")
            word = {"word": "hi", "start": 0.0, "end": 1.0}
            return {"language": "en", "segments": [{"text": "hi", "start": 0.0, "end": 1.0,
                                                    "words": [word]}],
                    "word_segments": [word]}

        monkeypatch.setattr(main, "run_pipeline", fake_pipeline)
        monkeypatch.setattr(oc, "_run_transcribe_and_align", fake_transcribe_and_align)
        return TestClient(main.app), seen   # no `with`: the startup preload does not run
    yield _make
    _drop_app_modules()


def _audio():
    return {"audio_file": ("a.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav")}


def test_asr_without_a_model_uses_the_default_even_with_an_empty_preload(client_for):
    client, seen = client_for(PRELOAD_MODEL="")
    r = client.post("/asr", files=_audio())
    assert r.status_code == 200, r.text
    assert seen["asr"] == "large-v3"

    r = client.post("/asr?model=", files=_audio())
    assert r.status_code == 200 and seen["asr"] == "large-v3"


def test_asr_resolves_aliases_and_rejects_unknown_models(client_for):
    client, seen = client_for(PRELOAD_MODEL="large-v3")
    assert client.post("/asr?model=whisper-medium", files=_audio()).status_code == 200
    assert seen["asr"] == "medium"
    r = client.post("/asr?model=large-v4", files=_audio())
    assert r.status_code == 400
    assert "Unknown model" in r.json()["detail"]


@pytest.mark.parametrize("model,expected", [
    ("turbo", "turbo"),
    ("distil-large-v3.5", "distil-large-v3.5"),
    ("medium.en", "medium.en"),
    ("whisper-1", "large-v3"),
])
def test_openai_endpoint_accepts_every_listed_model(client_for, model, expected):
    client, seen = client_for(PRELOAD_MODEL="")
    r = client.post("/v1/audio/transcriptions", data={"model": model},
                    files={"file": ("a.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav")})
    assert r.status_code == 200, r.text
    assert seen["openai"] == expected


def test_openai_endpoint_rejects_unknown_models(client_for):
    client, _ = client_for()
    r = client.post("/v1/audio/transcriptions", data={"model": "large-v4"},
                    files={"file": ("a.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav")})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "model"


def test_models_list_matches_what_is_accepted(client_for):
    client, _ = client_for(ALLOWED_MODELS="turbo")
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == ["whisper-1", "large-v3", "turbo"]


# --- timestamp_granularities[] (issue #39) ---------------------------------
#
# The field is read from the raw multipart form, so nothing validated it: an
# unknown value used to reach the pipeline and come back as 200 with
# `segments: []` and no `words`, i.e. the timestamps were silently dropped.

OPENAI_PATHS = ["/v1/audio/transcriptions", "/v1/audio/translations"]

INVALID_GRANULARITY_CASES = (
    [("foo", "verbose_json"), ("words", "verbose_json"), ("WORD", "verbose_json"),
     ("", "verbose_json"), ("word,segment", "verbose_json"),
     ("segment ", "verbose_json"), (" word", "verbose_json")]
    + [("word", "json"), ("foo", "json")]
)


@pytest.mark.parametrize("path", OPENAI_PATHS)
@pytest.mark.parametrize("value,response_format", INVALID_GRANULARITY_CASES)
def test_openai_rejects_invalid_timestamp_granularities(
        client_for, path, value, response_format):
    client, seen = client_for(PRELOAD_MODEL="")
    r = client.post(path, data={"model": "whisper-1", "response_format": response_format},
                    files={"file": ("a.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav"),
                           "timestamp_granularities[]": (None, value)})
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "timestamp_granularities[]"
    if value == "word":
        # Valid value, wrong format: the message must point at the format.
        assert "word" in error["message"] and "segment" in error["message"]
        assert "verbose_json" in error["message"]
    else:
        assert "word" in error["message"] and "segment" in error["message"]
        assert "verbose_json" not in error["message"]
    assert "openai" not in seen      # rejected before the pipeline ran


@pytest.mark.parametrize("path", OPENAI_PATHS)
def test_openai_rejects_unbracketed_timestamp_granularities(client_for, path):
    client, seen = client_for(PRELOAD_MODEL="")
    r = client.post(path, data={"model": "whisper-1", "response_format": "verbose_json"},
                    files={"file": ("a.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav"),
                           "timestamp_granularities": (None, "word")})
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "timestamp_granularities[]"
    assert "timestamp_granularities[]" in error["message"]
    assert "openai" not in seen


@pytest.mark.parametrize("values,words,segments,need_words", [
    (["word"], 1, 0, True),
    (["segment"], 0, 1, False),
    (["word", "segment"], 1, 1, True),
    (None, 0, 1, False),
])
def test_openai_timestamp_granularity_shapes(client_for, values, words, segments, need_words):
    client, seen = client_for(PRELOAD_MODEL="")
    files = [("file", ("a.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav"))]
    for value in values or []:
        files.append(("timestamp_granularities[]", (None, value)))
    r = client.post("/v1/audio/transcriptions",
                    data={"model": "whisper-1", "response_format": "verbose_json"},
                    files=files)
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body.get("words", [])) == words
    assert len(body["segments"]) == segments
    assert seen["need_word_timestamps"] is need_words
