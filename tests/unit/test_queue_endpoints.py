"""Simple-mode endpoints: a full GPU queue answers 503 with Retry-After
instead of queueing forever (issue #40).

The pipeline is faked and blocks while the queue fills, so no model or GPU
is needed.
"""

import asyncio
import io
import math
import os
import struct
import threading
import wave

import httpx
import pytest

from test_model_selection import MODEL_ENV, _drop_app_modules

QUEUE_ENV = ("MAX_QUEUE_SIZE", "GPU_CONCURRENCY", "JOB_DIR", "MAX_FILE_SIZE_MB",
             "MAX_AUDIO_SECONDS", "MAX_INFLIGHT_AUDIO_SECONDS",
             "MAX_QUEUED_AUDIO_SECONDS", "MAX_QUEUED_REQUESTS",
             "QUEUE_WAIT_TIMEOUT_SECONDS")


def _wav(seconds=1.0, rate=16000):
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
    def _make(**env):
        for key in MODEL_ENV + QUEUE_ENV:
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("JOB_DIR", str(tmp_path / "jobs"))
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        _drop_app_modules()
        import app.main as main
        import app.openai_compat as oc
        import app.queue as queue
        # A fresh semaphore and counters, as in a new process.
        queue._gpu_semaphore = None
        queue._requests_queued = 0
        queue._requests_in_flight = 0
        os.makedirs(str(tmp_path / "jobs"), exist_ok=True)
        release = threading.Event()
        calls = []

        def blocking_stage(*a, **k):
            calls.append(1)
            release.wait(10)
            return {"language": "en", "segments": [{"text": "hi", "start": 0.0,
                                                    "end": 1.0}]}

        def fake_pipeline(audio, model_name=None, **kwargs):
            result = blocking_stage()
            return result, None

        monkeypatch.setattr(main, "run_pipeline", fake_pipeline)
        monkeypatch.setattr(oc, "_run_transcribe_and_align", blocking_stage)
        return main.app, calls, release
    yield _make
    _drop_app_modules()


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test",
                             timeout=60)


async def _wait_for(predicate, timeout=10.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition was not met before the timeout")
        await asyncio.sleep(0.01)


async def _fill_queue(app, calls, release, waiters):
    """Start one in-flight request and ``waiters`` waiting ones."""
    import app.queue as queue
    async with _client(app) as c:
        tasks = [
            asyncio.create_task(c.post(
                "/asr", params={"diarize": "false"},
                files={"audio_file": ("a.wav", _wav(), "audio/wav")}))
            for _ in range(waiters + 1)
        ]
        await _wait_for(lambda: queue.get_queue_metrics()["requests_in_flight"] == 1)
        await _wait_for(lambda: queue.get_queue_metrics()["requests_queued"] == waiters)
        return tasks


def test_queue_full_asr_answers_503_with_retry_after(app_for):
    app, calls, release = app_for(MAX_QUEUE_SIZE="1", GPU_CONCURRENCY="1")
    import app.queue as queue

    async def scenario():
        tasks = await _fill_queue(app, calls, release, 1)
        async with _client(app) as c:
            r = await c.post("/asr", params={"diarize": "false"},
                             files={"audio_file": ("a.wav", _wav(), "audio/wav")})
            assert r.status_code == 503, r.text
            assert r.headers["Retry-After"] == str(queue.QUEUE_RETRY_AFTER_SECONDS)
            body = r.json()
            assert body["error"] == "queue_full"
            assert "queue is full" in body["detail"]
            # The refusal did not start another pipeline run.
            assert len(calls) == 1
        release.set()
        for t in tasks:
            assert (await t).status_code == 200

    asyncio.run(scenario())


def test_queue_full_openai_endpoints_answer_503(app_for):
    app, calls, release = app_for(MAX_QUEUE_SIZE="1", GPU_CONCURRENCY="1")
    import app.queue as queue

    async def scenario():
        tasks = await _fill_queue(app, calls, release, 1)
        async with _client(app) as c:
            for path in ("/v1/audio/transcriptions", "/v1/audio/translations"):
                r = await c.post(path, data={"model": "whisper-1"},
                                 files={"file": ("a.wav", _wav(), "audio/wav")})
                assert r.status_code == 503, r.text
                assert r.headers["Retry-After"] == str(queue.QUEUE_RETRY_AFTER_SECONDS)
                err = r.json()["error"]
                assert err["code"] == "queue_full"
                assert err["type"] == "server_error"
        assert len(calls) == 1
        release.set()
        for t in tasks:
            assert (await t).status_code == 200

    asyncio.run(scenario())


def test_queue_full_is_off_at_zero_max_queue_size(app_for):
    app, calls, release = app_for(MAX_QUEUE_SIZE="0", GPU_CONCURRENCY="1")
    import app.queue as queue

    async def scenario():
        assert queue.MAX_QUEUE_SIZE == 0
        async with _client(app) as c:
            tasks = [
                asyncio.create_task(c.post(
                    "/asr", params={"diarize": "false"},
                    files={"audio_file": ("a.wav", _wav(), "audio/wav")}))
                for _ in range(6)
            ]
            await _wait_for(lambda: queue.get_queue_metrics()["requests_in_flight"] == 1)
            # All five others wait instead of being refused.
            await _wait_for(lambda: queue.get_queue_metrics()["requests_queued"] == 5)
            release.set()
            responses = await asyncio.gather(*tasks)
        assert [r.status_code for r in responses] == [200] * 6
        assert len(calls) == 6

    asyncio.run(scenario())
