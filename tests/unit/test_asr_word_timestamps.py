"""Word timestamp defaults on /asr by output format.

Audio decoding and the local Pipeline stages are faked, so no model is loaded.
"""

import io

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
        seen = {"pipeline_calls": 0, "align_calls": 0}

        def fake_transcribe(audio, **kwargs):
            seen["pipeline_calls"] += 1
            seen["asr_need_words"] = kwargs["need_word_timestamps"]
            return Result(payload={
                "language": "en", "segments": [], "word_segments": [],
            })

        def fake_align(audio, result):
            seen["align_calls"] += 1
            return result

        def fake_diarize(audio, result, **kwargs):
            return result

        monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
        monkeypatch.setattr(pipeline, "align", fake_align)
        monkeypatch.setattr(pipeline, "diarize", fake_diarize)
        return TestClient(main.app), seen   # no `with`: the startup preload does not run
    yield _make
    _drop_app_modules()


def _audio():
    return {"audio_file": ("a.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav")}


@pytest.mark.parametrize("query,expected", [
    ("output_format=text", False),
    ("output_format=json", True),
    ("output_format=srt", True),
    ("output_format=text&word_timestamps=true", True),
    ("output_format=json&word_timestamps=false", False),
    ("output=text", False),
])
def test_asr_word_timestamps_default_by_format(client_for, query, expected):
    client, seen = client_for(PRELOAD_MODEL="large-v3")
    r = client.post(f"/asr?{query}", files=_audio())

    assert r.status_code == 200, r.text
    assert seen["pipeline_calls"] == 1
    # Diarization is on by default, so transcription is asked for words in
    # every case; Alignment settles whether the caller requested them.
    assert seen["asr_need_words"] is True
    assert seen["align_calls"] == int(expected)


def test_asr_openapi_word_timestamps_is_nullable_without_default(client_for):
    client, _ = client_for(PRELOAD_MODEL="large-v3")
    r = client.get("/openapi.json")

    assert r.status_code == 200, r.text
    params = r.json()["paths"]["/asr"]["post"]["parameters"]
    param = next(p for p in params if p["name"] == "word_timestamps")
    assert "default" not in param
    schema = param["schema"]
    assert "default" not in schema
    assert {"type": "boolean"} in schema.get("anyOf", [])
    assert {"type": "null"} in schema.get("anyOf", [])


@pytest.mark.parametrize("value,output_format,expected", [
    (None, "text", False),
    (None, "json", True),
    (None, "srt", True),
    (True, "text", True),
    (False, "json", False),
])
def test_resolve_word_timestamps(value, output_format, expected):
    from app.response_format import resolve_word_timestamps

    assert resolve_word_timestamps(value, output_format) is expected
