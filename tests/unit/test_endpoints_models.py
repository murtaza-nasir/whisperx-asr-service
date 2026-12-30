"""The /asr and OpenAI endpoints resolve models the same way.

Audio decoding and the local Pipeline stages are faked, so no model is loaded.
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
        import app.pipeline as pipeline
        from app.pipeline_run import Result

        async def fake_decode(src, dst):
            np.zeros(16000, dtype=np.int16).tofile(dst)
            return 1.0

        monkeypatch.setattr(audio_io, "decode_to_pcm", fake_decode)
        seen = {
            "pipeline_calls": 0,
            "calls": [],
            "diarize_calls": 0,
        }
        word = {"word": "hi", "start": 0.0, "end": 1.0}

        def fake_transcribe(audio, **kwargs):
            seen["pipeline_calls"] += 1
            seen["calls"].append(kwargs)
            seen["need_word_timestamps"] = kwargs["need_word_timestamps"]
            return Result(payload={
                "language": "en",
                "segments": [{"text": "hi", "start": 0.0, "end": 1.0,
                              "words": [dict(word)]}],
                "word_segments": [dict(word)],
            })

        def fake_align(audio, result):
            return result

        def fake_diarize(audio, result, **kwargs):
            seen["diarize_calls"] += 1
            return result

        monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
        monkeypatch.setattr(pipeline, "align", fake_align)
        monkeypatch.setattr(pipeline, "diarize", fake_diarize)
        return TestClient(main.app), seen   # no `with`: the startup preload does not run
    yield _make
    _drop_app_modules()


def _audio():
    return {"audio_file": ("a.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav")}


def test_asr_without_a_model_uses_the_default_even_with_an_empty_preload(client_for):
    client, seen = client_for(PRELOAD_MODEL="")
    r = client.post("/asr", files=_audio())
    assert r.status_code == 200, r.text
    assert seen["calls"][-1]["model_name"] == "large-v3"

    r = client.post("/asr?model=", files=_audio())
    assert r.status_code == 200 and seen["calls"][-1]["model_name"] == "large-v3"


def test_asr_resolves_aliases_and_rejects_unknown_models(client_for):
    client, seen = client_for(PRELOAD_MODEL="large-v3")
    assert client.post("/asr?model=whisper-medium", files=_audio()).status_code == 200
    assert seen["calls"][-1]["model_name"] == "medium"
    r = client.post("/asr?model=large-v4", files=_audio())
    assert r.status_code == 400
    assert "Unknown model" in r.json()["detail"]


@pytest.mark.parametrize("query", ["output_format=xml", "output=xml"])
def test_invalid_output_format_is_rejected_before_the_upload_is_read(
    client_for, monkeypatch, query
):
    client, seen = client_for(PRELOAD_MODEL="large-v3")

    async def fail_receive(self, upload, max_bytes):
        raise AssertionError("The upload must not be read for an invalid output format")

    monkeypatch.setattr("app.audio_io.AudioJob.receive", fail_receive)
    r = client.post(f"/asr?{query}", files=_audio())

    assert r.status_code == 400, r.text
    assert r.json() == {"detail": "Unsupported output format: xml"}
    assert seen["pipeline_calls"] == 0


def test_invalid_output_format_wins_over_audio_decode_error(client_for, monkeypatch):
    client, seen = client_for(PRELOAD_MODEL="large-v3")

    def fail_decode(src, dst):
        raise RuntimeError("Failed to load audio")

    monkeypatch.setattr("app.audio_io.decode_to_pcm", fail_decode)
    r = client.post("/asr?output_format=xml", files=_audio())

    assert r.status_code == 400, r.text
    assert r.json() == {"detail": "Unsupported output format: xml"}
    assert seen["pipeline_calls"] == 0


@pytest.mark.parametrize("output_format", ["json", "text", "srt", "vtt", "tsv"])
def test_supported_output_formats_still_run_the_pipeline(client_for, output_format):
    client, seen = client_for(PRELOAD_MODEL="large-v3")
    r = client.post(f"/asr?output_format={output_format}", files=_audio())

    assert r.status_code == 200, r.text
    assert seen["pipeline_calls"] == 1


def test_legacy_output_alias_still_wins_over_output_format(client_for):
    client, seen = client_for(PRELOAD_MODEL="large-v3")
    r = client.post("/asr?output_format=srt&output=text", files=_audio())

    assert r.status_code == 200, r.text
    assert r.json() == {"text": "hi"}
    assert seen["pipeline_calls"] == 1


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
    assert seen["calls"][-1]["model_name"] == expected


@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/v1/audio/translations"])
def test_openai_endpoint_rejects_unknown_models(client_for, path):
    client, _ = client_for()
    r = client.post(path, data={"model": "large-v4"},
                    files={"file": ("a.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav")})
    assert r.status_code == 400, r.text
    assert r.json()["error"]["param"] == "model"


def test_models_list_matches_what_is_accepted(client_for):
    client, _ = client_for(ALLOWED_MODELS="turbo")
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == ["whisper-1", "large-v3", "turbo"]


def _file():
    return {"file": ("a.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav")}


def _assert_envelope(r, param):
    """The 400 + OpenAI envelope every client error on /v1 uses."""
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == param
    assert error["message"]
    assert "code" in error


# An empty or omitted model is not an error: resolve_model_name falls back
# to the server default model, on both OpenAI endpoints.
@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/v1/audio/translations"])
@pytest.mark.parametrize("model", [None, "", "   "])
def test_openai_empty_or_missing_model_uses_the_server_default(client_for, path, model):
    client, seen = client_for(PRELOAD_MODEL="")
    data = {} if model is None else {"model": model}
    r = client.post(path, data=data, files=_file())
    assert r.status_code == 200, r.text
    assert r.json() == {"text": "hi"}
    assert seen["calls"][-1]["model_name"] == "large-v3"


# RequestValidationError is raised before the handler runs, so these failed
# with FastAPI's own 422 {"detail": [...]} instead of the OpenAI envelope.


def test_openai_invalid_response_format_uses_error_envelope(client_for):
    client, _ = client_for()
    r = client.post("/v1/audio/transcriptions",
                    data={"model": "whisper-1", "response_format": "foo"},
                    files=_file())
    _assert_envelope(r, "response_format")


def test_openai_out_of_range_temperature_uses_error_envelope(client_for):
    client, _ = client_for()
    r = client.post("/v1/audio/transcriptions",
                    data={"model": "whisper-1", "temperature": "2"}, files=_file())
    _assert_envelope(r, "temperature")


def test_openai_missing_file_uses_error_envelope(client_for):
    client, _ = client_for()
    _assert_envelope(client.post("/v1/audio/transcriptions",
                                 data={"model": "whisper-1"}), "file")


def test_asr_validation_stays_on_fastapi_422(client_for):
    client, _ = client_for()
    r = client.post("/asr?word_timestamps=notabool", files=_audio())
    assert r.status_code == 422, r.text
    assert "detail" in r.json()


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
    assert seen["pipeline_calls"] == 0  # rejected before the pipeline ran


@pytest.mark.parametrize("path", OPENAI_PATHS)
def test_openai_ignores_timestamp_granularities_without_brackets(client_for, path):
    """A field with this name is ignored, as in earlier versions."""
    client, seen = client_for(PRELOAD_MODEL="")
    r = client.post(path, data={"model": "whisper-1", "response_format": "json"},
                    files={"file": ("a.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav"),
                           "timestamp_granularities": (None, "word")})
    assert r.status_code == 200, r.text
    assert seen["pipeline_calls"] == 1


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
    assert seen["diarize_calls"] == 0


@pytest.mark.parametrize("path", OPENAI_PATHS)
def test_openai_endpoints_never_diarize(client_for, path):
    client, seen = client_for(PRELOAD_MODEL="")
    r = client.post(path, data={"model": "whisper-1"}, files=_file())
    assert r.status_code == 200, r.text
    assert seen["diarize_calls"] == 0


@pytest.mark.parametrize("query,fragment", [
    ("?task=foo", "Unknown task"),
    ("?language=zz", "Unknown language code"),
])
def test_asr_rejects_invalid_task_and_language(client_for, query, fragment):
    """An unsupported task or language is a client error, not a 500, and it
    is refused before the request reaches the pipeline."""
    client, seen = client_for(PRELOAD_MODEL="medium")
    r = client.post("/asr" + query, files=_audio())
    assert r.status_code == 400, r.text
    assert fragment in r.json()["detail"]
    assert seen["calls"] == []


@pytest.mark.parametrize("query,task,language", [
    ("", "transcribe", (None,)),
    ("?language=", "transcribe", (None,)),
    ("?task=", "transcribe", (None,)),
    ("?task=translate&language=es", "translate", ("es",)),
])
def test_asr_passes_valid_task_and_language_to_pipeline(client_for, query, task, language):
    """Omitted values, the empty language parameter and valid values keep
    working exactly as before."""
    client, seen = client_for(PRELOAD_MODEL="medium")
    r = client.post("/asr" + query, files=_audio())
    assert r.status_code == 200, r.text
    assert seen["calls"][-1]["task"] == task
    assert seen["calls"][-1]["language"] in language


def test_transcriptions_rejects_invalid_language_with_openai_error(client_for):
    client, _ = client_for(PRELOAD_MODEL="medium")
    r = client.post("/v1/audio/transcriptions",
                    data={"model": "whisper-1", "language": "zz"},
                    files={"file": ("a.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav")})
    assert r.status_code == 400, r.text
    assert r.json()["error"]["param"] == "language"
    assert r.json()["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize("backend", ["qwen3", "external"])
@pytest.mark.parametrize("language", ["fil", "English"])
def test_other_backends_get_the_language_as_sent(client_for, backend, language):
    """The language list of Whisper applies to translation only."""
    client, seen = client_for(PRELOAD_MODEL="", ASR_BACKEND=backend)
    r = client.post(f"/asr?language={language}", files=_audio())
    assert r.status_code == 200, r.text
    assert seen["calls"][-1]["language"] == language
    r = client.post(f"/asr?task=translate&language={language}", files=_audio())
    assert r.status_code == 400, r.text
