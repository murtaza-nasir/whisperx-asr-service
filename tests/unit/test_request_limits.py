"""Simple-mode endpoints: size and length limits, admission (503 with
Retry-After), job dir cleanup, the diarization status and /health.

The pipeline is faked; audio is decoded for real (ffmpeg, or the stub
whisperx decoder when ffmpeg is missing).
"""

import asyncio
import io
import json
import math
import os
import struct
import time
import wave

import httpx
import pytest

from test_model_selection import MODEL_ENV, _drop_app_modules

LIMIT_ENV = ("MAX_FILE_SIZE_MB", "MAX_AUDIO_SECONDS", "MAX_INFLIGHT_AUDIO_SECONDS",
             "MAX_QUEUED_AUDIO_SECONDS", "MAX_QUEUED_REQUESTS", "QUEUE_WAIT_TIMEOUT_SECONDS",
             "JOB_DIR", "HEALTH_MIN_DISK_FREE_MB", "DIARIZE_ON_ERROR")


def _wav(seconds=2.0, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(6000 * math.sin(i / 7.0)))
                               for i in range(int(seconds * rate))))
    return buf.getvalue()


@pytest.fixture
def app_for(monkeypatch, tmp_path):
    def _make(pipeline_seconds=0.0, diarization_status=None, **env):
        for key in MODEL_ENV + LIMIT_ENV:
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("JOB_DIR", str(tmp_path / "jobs"))
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        _drop_app_modules()
        import app.main as main
        import app.openai_compat as oc
        import app.pipeline as pipeline
        from app.pipeline_run import Result
        os.makedirs(str(tmp_path / "jobs"), exist_ok=True)
        calls = []

        def fake_transcribe(audio, **kwargs):
            calls.append(len(audio))
            time.sleep(pipeline_seconds)
            return Result(payload={
                "language": "en",
                "segments": [{"text": "hi", "start": 0.0, "end": 1.0}],
                "word_segments": [],
            })

        def fake_align(audio, result):
            return result

        def fake_diarize(audio, result, **kwargs):
            return Result(
                payload=result.payload,
                speaker_embeddings=result.speaker_embeddings,
                diarization_status=diarization_status or result.diarization_status,
                alignment_status=result.alignment_status,
            )

        monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
        monkeypatch.setattr(pipeline, "align", fake_align)
        monkeypatch.setattr(pipeline, "diarize", fake_diarize)
        return main.app, calls, tmp_path / "jobs"
    yield _make
    _drop_app_modules()


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test",
                             timeout=60)


def _post_asr(client, seconds=2.0, params=None):
    return client.post("/asr", params=params or {"diarize": "false"},
                       files={"audio_file": ("a.wav", _wav(seconds), "audio/wav")})


def test_the_stage_gets_the_decoded_audio_and_the_job_dir_is_removed(app_for):
    app, calls, jobs = app_for()

    async def scenario():
        async with _client(app) as c:
            r = await _post_asr(c, 2.0)
            assert r.status_code == 200, r.text
            r = await c.post("/v1/audio/transcriptions", data={"model": "whisper-1"},
                             files={"file": ("a.wav", _wav(1.0), "audio/wav")})
            assert r.status_code == 200, r.text

    asyncio.run(scenario())
    assert calls[0] == 32000                     # 2 s at 16 kHz, loaded in the worker
    assert calls[1] == 16000                     # 1 s at 16 kHz
    assert os.listdir(jobs) == []


def test_the_job_dir_is_removed_when_the_pipeline_fails(app_for, monkeypatch):
    app, _, jobs = app_for()
    import app.pipeline as pipeline

    def broken(*a, **k):
        raise RuntimeError("stage failed")

    monkeypatch.setattr(pipeline, "transcribe", broken)

    async def scenario():
        async with _client(app) as c:
            r = await _post_asr(c)
            assert r.status_code == 500

    asyncio.run(scenario())
    assert os.listdir(jobs) == []


def test_an_upload_over_max_file_size_is_a_413(app_for):
    app, calls, jobs = app_for(MAX_FILE_SIZE_MB="1")

    async def scenario():
        async with _client(app) as c:
            r = await _post_asr(c, 60.0)        # ~1.9 MB
            assert r.status_code == 413, r.text
            r = await c.post("/v1/audio/transcriptions", data={"model": "whisper-1"},
                             files={"file": ("a.wav", _wav(60.0), "audio/wav")})
            assert r.status_code == 413
            assert r.json()["error"]["code"] == "file_too_large"

    asyncio.run(scenario())
    assert calls == [] and os.listdir(jobs) == []


def test_audio_over_max_audio_seconds_is_a_413(app_for):
    app, calls, _ = app_for(MAX_AUDIO_SECONDS="5")

    async def scenario():
        async with _client(app) as c:
            r = await _post_asr(c, 8.0)
            assert r.status_code == 413, r.text
            assert "too long" in r.json()["detail"]
            r = await c.post("/v1/audio/transcriptions", data={"model": "whisper-1"},
                             files={"file": ("a.wav", _wav(8.0), "audio/wav")})
            assert r.status_code == 413 and r.json()["error"]["code"] == "audio_too_long"
            r = await _post_asr(c, 3.0)
            assert r.status_code == 200

    asyncio.run(scenario())
    assert len(calls) == 1


def test_overload_is_a_503_with_retry_after_and_the_queue_drains(app_for):
    """In-flight budget of 3 s, queue of one: of three 2 s requests the first
    runs, the second waits, the third is refused."""
    app, calls, jobs = app_for(pipeline_seconds=1.5, MAX_INFLIGHT_AUDIO_SECONDS="3",
                               MAX_QUEUED_REQUESTS="1")

    async def scenario():
        async with _client(app) as c:
            first = asyncio.create_task(_post_asr(c, 2.0))
            await asyncio.sleep(0.3)
            second = asyncio.create_task(_post_asr(c, 2.0))
            await asyncio.sleep(0.3)
            third = await _post_asr(c, 2.0)
            assert third.status_code == 503, third.text
            assert int(third.headers["Retry-After"]) >= 30
            body = third.json()
            assert body["error"] == "busy" and body["queue"]["queued_requests"] == 1

            health = await c.get("/health")
            assert health.status_code == 200
            assert health.json()["admission"]["saturated"] is True

            r1, r2 = await first, await second
            assert r1.status_code == r2.status_code == 200
            health = (await c.get("/health")).json()["admission"]
            assert health["inflight_requests"] == 0 and health["queued_requests"] == 0
            assert health["admission_rejections_total"] == 1

    asyncio.run(scenario())
    assert len(calls) == 2 and os.listdir(jobs) == []


def test_openai_endpoint_overload_is_a_503(app_for):
    app, _, _ = app_for(pipeline_seconds=1.5, MAX_INFLIGHT_AUDIO_SECONDS="1",
                        MAX_QUEUED_REQUESTS="1", QUEUE_WAIT_TIMEOUT_SECONDS="0.2")

    async def scenario():
        async with _client(app) as c:
            first = asyncio.create_task(_post_asr(c, 2.0))
            await asyncio.sleep(0.3)
            r = await c.post("/v1/audio/transcriptions", data={"model": "whisper-1"},
                             files={"file": ("a.wav", _wav(1.0), "audio/wav")})
            assert r.status_code == 503
            assert r.headers["Retry-After"]
            assert r.json()["error"]["code"] == "server_busy"
            assert (await first).status_code == 200

    asyncio.run(scenario())


def test_queue_full_is_a_503_not_a_500_on_both_sync_endpoints(app_for, monkeypatch):
    """When the simple-mode queue is full, run_in_queue raises QueueFull and
    both synchronous endpoints answer 503 with Retry-After (never 500), and
    the admission rejection counter is not incremented."""
    app, _, _ = app_for()
    # Imported after app_for(): it drops and reimports the app modules, so
    # QueueFull must be the class object the fresh modules were built with.
    from app.queue import QueueFull

    import app.main as main
    import app.openai_compat as oc

    snapshot = {"requests_queued": 32, "requests_in_flight": 1,
                "requests_rejected": 1, "gpu_concurrency": 1, "max_queue_size": 32}

    async def queue_full(*args, **kwargs):
        raise QueueFull(snapshot=snapshot)

    monkeypatch.setattr(main, "run_in_queue", queue_full)
    monkeypatch.setattr(oc, "run_in_queue", queue_full)

    async def scenario():
        async with _client(app) as c:
            r = await _post_asr(c)
            assert r.status_code == 503, r.text
            assert r.headers["Retry-After"] == "30"
            body = r.json()
            assert body["error"] == "busy" and body["reason"] == "queue_full"
            assert body["retry_after"] == 30 and body["queue"] == snapshot

            r = await c.post("/v1/audio/transcriptions", data={"model": "whisper-1"},
                             files={"file": ("a.wav", _wav(1.0), "audio/wav")})
            assert r.status_code == 503, r.text
            assert r.headers["Retry-After"] == "30"
            body = r.json()
            assert body["error"]["code"] == "server_busy"
            assert body["retry_after"] == 30 and body["queue"] == snapshot

            health = (await c.get("/health")).json()
            assert health["admission"]["admission_rejections_total"] == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("output", ["json", "text", "srt"])
def test_a_failed_diarization_is_reported(app_for, output):
    app, _, _ = app_for(
        diarization_status={"status": "failed", "error": "CUDA out of memory"}
    )

    async def scenario():
        async with _client(app) as c:
            r = await _post_asr(c, params={"diarize": "true", "output": output})
            assert r.status_code == 200
            assert r.headers["X-Diarization-Status"] == "failed"
            if output == "json":
                assert r.json()["diarization"] == {"status": "failed", "error": "CUDA out of memory"}

    asyncio.run(scenario())


def test_health_is_503_when_the_job_disk_is_low(app_for):
    app, _, _ = app_for(HEALTH_MIN_DISK_FREE_MB="1e15")

    async def scenario():
        async with _client(app) as c:
            r = await c.get("/health")
            assert r.status_code == 503
            body = r.json()
            assert body["status"] == "degraded" and "disk" in body["reasons"][0]

    asyncio.run(scenario())

def test_an_async_job_runs_through_the_planner_and_stores_the_result(app_for, monkeypatch):
    app, _, jobs_dir = app_for()
    import app.pipeline as pipeline
    from app.pipeline_run import Result

    seen = []
    word = {"word": "hi", "start": 0.0, "end": 1.0}

    def fake_transcribe(audio, **kwargs):
        seen.append(("transcribe", kwargs))
        return Result(
            payload={
                "language": "en",
                "segments": [{"text": "hi", "start": 0.0, "end": 1.0,
                              "words": [dict(word)]}],
                "word_segments": [dict(word)],
            },
            _provider_words=True,
        )

    def fake_align(audio, result):
        seen.append(("align",))
        return result

    def fake_diarize(audio, result, **kwargs):
        seen.append(("diarize",))
        return result

    monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
    monkeypatch.setattr(pipeline, "align", fake_align)
    monkeypatch.setattr(pipeline, "diarize", fake_diarize)

    async def scenario():
        async with _client(app) as c:
            r = await c.post(
                "/jobs",
                params={"diarize": "false", "word_timestamps": "true"},
                files={"audio_file": ("a.wav", _wav(1.0), "audio/wav")},
            )
            assert r.status_code == 202, r.text
            job_id = r.json()["job_id"]
            for _ in range(200):
                body = (await c.get(f"/jobs/{job_id}")).json()
                if body["status"] in ("done", "error"):
                    break
                await asyncio.sleep(0.02)
            assert body["status"] == "done", body
            response = await c.get(f"/jobs/{job_id}/result")
            assert response.status_code == 200, response.text
            raw = json.loads(open(os.path.join(
                str(jobs_dir), job_id, "result.json")).read())
            return response.json(), raw

    body, raw = asyncio.run(scenario())
    assert [entry[0] for entry in seen] == ["transcribe"]
    assert seen[0][1]["need_word_timestamps"] is True
    assert body["alignment"] == {"status": "ok", "source": "provider"}
    assert set(raw) == {"result", "speaker_embeddings"}
    assert raw["result"]["_alignment"] == {"status": "ok", "source": "provider"}
    assert "_provider_words" not in raw["result"]
    assert "_asr_backend" not in raw["result"]


def test_a_speakers_only_job_runs_only_diarize_and_is_json_only(app_for, monkeypatch):
    app, _, _ = app_for(HF_TOKEN="test-token")
    import app.pipeline as pipeline
    from app.pipeline_run import Result

    seen = []

    def fake_transcribe(audio, **kwargs):
        raise AssertionError("task=diarize must not transcribe")

    def fake_align(audio, result):
        raise AssertionError("task=diarize must not align")

    def fake_diarize(audio, result, **kwargs):
        seen.append((dict(result.payload), kwargs))
        result.payload["turns"] = [
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
        ]
        result.payload["duration"] = 1.0
        result.diarization_status = {"status": "ok"}
        return result

    monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
    monkeypatch.setattr(pipeline, "align", fake_align)
    monkeypatch.setattr(pipeline, "diarize", fake_diarize)

    async def scenario():
        async with _client(app) as c:
            r = await c.post(
                "/jobs",
                params={"task": "diarize"},
                files={"audio_file": ("a.wav", _wav(1.0), "audio/wav")},
            )
            assert r.status_code == 202, r.text
            job_id = r.json()["job_id"]
            for _ in range(200):
                body = (await c.get(f"/jobs/{job_id}")).json()
                if body["status"] in ("done", "error"):
                    break
                await asyncio.sleep(0.02)
            assert body["status"] == "done", body
            response = await c.get(f"/jobs/{job_id}/result")
            rejected = await c.get(f"/jobs/{job_id}/result",
                                   params={"output_format": "srt"})
            return response, rejected

    response, rejected = asyncio.run(scenario())
    assert response.status_code == 200, response.text
    assert response.json()["task"] == "diarize"
    assert response.json()["turns"][0]["speaker"] == "SPEAKER_00"
    assert response.json()["diarization"] == {"status": "ok"}
    assert rejected.status_code == 400
    assert len(seen) == 1
    assert seen[0][0] == {"task": "diarize"}
    assert seen[0][1] == {
        "num_speakers": None,
        "min_speakers": None,
        "max_speakers": None,
        "return_speaker_embeddings": False,
    }

def test_a_legacy_stored_job_result_is_readable_over_http(app_for):
    app, _, _ = app_for()
    import app.main as main
    import app.jobs as jobs_mod

    manager = main.get_jobs()
    job = manager.store.create(
        params={"model": "tiny", "language": "en"},
        key="legacy",
        filename="a.wav",
    )
    os.makedirs(job.dir, exist_ok=True)
    job.status = jobs_mod.DONE
    job.started_at = job.created_at
    job.finished_at = time.time()
    job.audio_seconds = 1.0
    job.save()
    with open(job.result_path, "w") as handle:
        json.dump({
            "result": {
                "language": "de",
                "segments": [{"start": 0.0, "end": 1.0, "text": "hallo",
                              "speaker": "SPEAKER_00"}],
                "_diarization": {"status": "ok"},
                "_alignment": {"status": "ok", "source": "provider"},
            },
            "speaker_embeddings": {"SPEAKER_00": [0.5]},
        }, handle)

    async def scenario():
        async with _client(app) as c:
            return await c.get(f"/jobs/{job.id}/result",
                               params={"output_format": "json"})

    response = asyncio.run(scenario())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["language"] == "de"
    assert body["segments"][0]["speaker"] == "SPEAKER_00"
    assert body["diarization"] == {"status": "ok"}
    assert body["alignment"] == {"status": "ok", "source": "provider"}
    assert response.headers["x-diarization-status"] == "ok"
