"""Undecodable uploads are a sanitized 400, not a leaking 500.

The decode step is faked to raise the AudioDecodeError ffmpeg produces for
a corrupt file, stderr text and server temp path included. The responses
must carry only the generic message; the full text stays in the logs.
"""

import io
import logging

import pytest

from test_endpoints_models import client_for  # noqa: F401  (fixture)

GENERIC = "Could not decode the uploaded audio file."
RAW_DECODE_ERROR = (
    "Failed to load audio: [mp3 @ 0x7f8c1a] Failed to open "
    "/tmp/whisperx-jobs/deadbeefcafe/upload.mp3: Invalid data found when "
    "processing input"
)

PAYLOADS = [
    pytest.param(b"", id="empty-file"),
    pytest.param(b"not audio at all" * 20, id="text-as-mp3"),
]


def _fail_decode(monkeypatch):
    import app.audio_io as audio_io

    async def fail_decode(src, dst):
        raise audio_io.AudioDecodeError(RAW_DECODE_ERROR)

    monkeypatch.setattr(audio_io, "decode_to_pcm", fail_decode)


def _assert_no_leak(text):
    for fragment in (
        "Failed to load audio",
        "/tmp/",
        "whisperx-jobs",
        "deadbeefcafe",
        "upload.mp3",
        "Invalid data found",
        "ffmpeg",
    ):
        assert fragment not in text


def _assert_logged(caplog):
    assert "Failed to load audio" in caplog.text
    assert "/tmp/whisperx-jobs/deadbeefcafe/upload.mp3" in caplog.text


@pytest.mark.parametrize("payload", PAYLOADS)
def test_asr_undecodable_upload_is_a_sanitized_400(
        client_for, monkeypatch, payload, caplog):
    client, seen = client_for(PRELOAD_MODEL="large-v3")
    _fail_decode(monkeypatch)
    with caplog.at_level(logging.WARNING):
        r = client.post(
            "/asr",
            files={"audio_file": ("bad.mp3", io.BytesIO(payload), "audio/mpeg")},
        )
    assert r.status_code == 400, r.text
    assert r.json() == {"detail": GENERIC}
    _assert_no_leak(r.text)
    _assert_logged(caplog)
    assert seen["pipeline_calls"] == 0


@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/v1/audio/translations"])
@pytest.mark.parametrize("payload", PAYLOADS)
def test_openai_undecodable_upload_is_a_sanitized_400(
        client_for, monkeypatch, path, payload, caplog):
    client, seen = client_for(PRELOAD_MODEL="large-v3")
    _fail_decode(monkeypatch)
    with caplog.at_level(logging.WARNING):
        r = client.post(
            path,
            data={"model": "whisper-1"},
            files={"file": ("bad.mp3", io.BytesIO(payload), "audio/mpeg")},
        )
    assert r.status_code == 400, r.text
    assert r.json() == {
        "error": {
            "message": GENERIC,
            "type": "invalid_request_error",
            "param": "file",
            "code": "decode_failed",
        }
    }
    _assert_no_leak(r.text)
    _assert_logged(caplog)
    assert "openai" not in seen


@pytest.mark.parametrize("payload", PAYLOADS)
def test_jobs_undecodable_upload_is_a_sanitized_400(
        client_for, monkeypatch, payload, caplog):
    monkeypatch.setenv("ASYNC_JOBS_ENABLED", "true")
    client, _ = client_for(PRELOAD_MODEL="large-v3")
    _fail_decode(monkeypatch)
    with caplog.at_level(logging.WARNING):
        r = client.post(
            "/jobs",
            files={"audio_file": ("bad.mp3", io.BytesIO(payload), "audio/mpeg")},
        )
    assert r.status_code == 400, r.text
    assert r.json() == {"detail": GENERIC}
    _assert_no_leak(r.text)
    _assert_logged(caplog)


def test_jobs_listing_disabled_blames_the_listing_not_async_jobs(
        client_for, monkeypatch):
    monkeypatch.setenv("ASYNC_JOBS_ENABLED", "true")
    monkeypatch.delenv("JOBS_LIST_ENABLED", raising=False)
    client, _ = client_for()
    r = client.get("/jobs")
    assert r.status_code == 404, r.text
    body = r.json()
    assert body["error"] == "not_found"
    assert "JOBS_LIST_ENABLED" in body["detail"]
    assert "listing" in body["detail"].lower()
    assert "ASYNC_JOBS_ENABLED=false" not in body["detail"]


def test_jobs_listing_still_blames_async_jobs_when_they_are_off(
        client_for, monkeypatch):
    monkeypatch.setenv("ASYNC_JOBS_ENABLED", "false")
    monkeypatch.setenv("JOBS_LIST_ENABLED", "true")
    client, _ = client_for()
    r = client.get("/jobs")
    assert r.status_code == 404, r.text
    assert r.json()["detail"] == (
        "Asynchronous jobs are disabled (ASYNC_JOBS_ENABLED=false)."
    )
