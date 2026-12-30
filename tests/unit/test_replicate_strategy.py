"""The Replicate strategy runs the Pipeline planner and exchanges Results."""

import asyncio
import inspect
import io
import json
import math
import pickle
import struct
import sys
import types
import wave

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute

from app.pipeline_run import PipelineRequest, Result


AUDIO = np.zeros(1600, dtype=np.float32)


def _wav(seconds=0.5, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(6000 * math.sin(i / 7.0)))
                               for i in range(int(seconds * rate))))
    return buf.getvalue()


class _FakeRemoteMethod:
    """A Ray Serve handle method that pickles values across the boundary."""

    def __init__(self, func):
        self._func = func
        self.calls = []

    async def remote(self, *args, **kwargs):
        args = pickle.loads(pickle.dumps(args))
        kwargs = pickle.loads(pickle.dumps(kwargs))
        self.calls.append((args, kwargs))
        value = self._func(*args, **kwargs)
        if inspect.isawaitable(value):
            value = await value
        return pickle.loads(pickle.dumps(value))


class FakePipelineHandle:
    def __init__(self, run, ping=None):
        self.run = _FakeRemoteMethod(run)
        self.ping = _FakeRemoteMethod(ping or (lambda: {
            "stage": "pipeline",
            "ready": True,
            "busy": False,
            "loaded_models": [],
        }))


class _BoundDeployment:
    def __init__(self, cls, args, kwargs):
        self.cls = cls
        self.args = args
        self.kwargs = kwargs


@pytest.fixture
def serve_modules(monkeypatch, tmp_path):
    for name in (
        "PRELOAD_MODEL", "DEFAULT_MODEL", "OPENAI_WHISPER1_MODEL",
        "ALLOWED_MODELS", "HF_TOKEN", "DIARIZE_BACKEND", "ASR_BACKEND",
        "SERVE_MODE", "PIPELINE_STRATEGY", "MAX_FILE_SIZE_MB",
        "MAX_AUDIO_SECONDS", "MAX_INFLIGHT_AUDIO_SECONDS",
        "MAX_QUEUED_AUDIO_SECONDS", "MAX_QUEUED_REQUESTS",
        "QUEUE_WAIT_TIMEOUT_SECONDS", "MAX_LOADED_MODELS",
        "ASYNC_JOBS_ENABLED", "JOBS_LIST_ENABLED",
    ):
        monkeypatch.delenv(name, raising=False)
    job_dir = tmp_path / "jobs"
    monkeypatch.setenv("JOB_DIR", str(job_dir))
    monkeypatch.setenv("DEVICE", "cpu")

    def batch(**_options):
        return lambda fn: fn

    def ingress(_app):
        return lambda cls: cls

    def deployment(**options):
        def decorate(cls):
            def bind(cls_, *args, **kwargs):
                return _BoundDeployment(cls_, args, kwargs)
            cls.bind = classmethod(bind)
            cls._deployment_options = options
            return cls
        return decorate

    ray = types.ModuleType("ray")
    ray.__path__ = []
    ray.nodes = lambda: []
    ray_exceptions = types.ModuleType("ray.exceptions")
    serve = types.ModuleType("ray.serve")
    serve.__path__ = []
    serve.deployment = deployment
    serve.batch = batch
    serve.ingress = ingress
    serve_exceptions = types.ModuleType("ray.serve.exceptions")
    serve.exceptions = serve_exceptions
    ray.serve = serve
    ray.exceptions = ray_exceptions
    for name, module in (
        ("ray", ray),
        ("ray.exceptions", ray_exceptions),
        ("ray.serve", serve),
        ("ray.serve.exceptions", serve_exceptions),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    keep = {"app", "app.metrics", "app.pipeline_run"}

    def drop_app_modules():
        for name in list(sys.modules):
            if (name == "app" or name.startswith("app.")) and name not in keep:
                sys.modules.pop(name, None)

    drop_app_modules()
    try:
        import app.serve_deployments as serve_deployments
        import app.serve_app as serve_app
        yield types.SimpleNamespace(
            serve_deployments=serve_deployments,
            serve_app=serve_app,
            job_dir=job_dir,
        )
    finally:
        drop_app_modules()


def _bound_app(source, ingress):
    app = FastAPI()
    for route in source.router.routes:
        if not isinstance(route, APIRoute):
            continue
        endpoint = getattr(ingress, route.endpoint.__name__)
        app.add_api_route(
            route.path,
            endpoint,
            methods=sorted(route.methods),
            name=route.name,
            response_model=route.response_model,
            status_code=route.status_code,
            response_class=route.response_class,
            tags=route.tags,
            summary=route.summary,
            description=route.description,
            responses=route.responses,
            deprecated=route.deprecated,
            operation_id=route.operation_id,
        )
    return app


def _client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        timeout=60,
    )


def test_full_pipeline_deployment_runs_the_planner_with_local_stages(
        serve_modules, monkeypatch):
    import torch
    import app.pipeline as pipeline

    deployments = serve_modules.serve_deployments
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1, raising=False)
    monkeypatch.setattr(torch, "set_num_threads", lambda _n: None, raising=False)
    monkeypatch.setattr(
        deployments, "preload_whisper_model", lambda where="startup": None)
    monkeypatch.setattr(
        deployments, "preload_diarization_pipeline", lambda where="startup": False)

    calls = []

    def transcribe(audio, **kwargs):
        calls.append(("transcribe", audio, kwargs))
        return Result(payload={
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
        })

    def align(audio, result):
        calls.append(("align", audio, result))
        result.alignment_status = {"status": "ok"}
        return result

    def diarize(audio, result, **kwargs):
        calls.append(("diarize", audio, kwargs))
        return result

    monkeypatch.setattr(pipeline, "transcribe", transcribe)
    monkeypatch.setattr(pipeline, "align", align)
    monkeypatch.setattr(pipeline, "diarize", diarize)

    deployment = deployments.FullPipelineDeployment()
    request = PipelineRequest(
        model="tiny",
        language="en",
        task="transcribe",
        initial_prompt="prompt",
        hotwords="hotword",
        word_timestamps=True,
        should_diarize=False,
    )

    result = asyncio.run(deployment.run(AUDIO, request))

    assert isinstance(result, Result)
    assert result.payload["language"] == "en"
    assert result.alignment_status == {"status": "ok"}
    assert [name for name, _, _ in calls] == ["transcribe", "align"]
    assert calls[0][1] is AUDIO
    assert calls[0][2] == {
        "model_name": "tiny",
        "language": "en",
        "task": "transcribe",
        "initial_prompt": "prompt",
        "hotwords": "hotword",
        "need_word_timestamps": True,
    }
    assert isinstance(calls[1][2], Result)
    assert calls[1][2].payload["segments"][0]["text"] == "hello"
    assert calls[1][1] is AUDIO


def test_result_survives_serialization_with_backend_facts_and_public_fields():
    result = Result(
        payload={
            "language": "de",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hallo"}],
            "word_segments": [{"word": "hallo", "start": 0.0, "end": 1.0}],
        },
        speaker_embeddings={"SPEAKER_00": [0.5, 0.25]},
        diarization_status={"status": "ok"},
        alignment_status={"status": "ok", "source": "provider"},
        _asr_backend="external",
        _language_name="de",
        _qwen_align=True,
        _provider_words=True,
        _segments_from_provider_words=True,
    )

    restored = pickle.loads(pickle.dumps(result))

    assert restored == result
    assert restored.payload == {
        "language": "de",
        "segments": [{"start": 0.0, "end": 1.0, "text": "hallo"}],
        "word_segments": [{"word": "hallo", "start": 0.0, "end": 1.0}],
    }
    assert restored.speaker_embeddings == {"SPEAKER_00": [0.5, 0.25]}
    assert restored.diarization_status == {"status": "ok"}
    assert restored.alignment_status == {"status": "ok", "source": "provider"}
    assert restored._asr_backend == "external"
    assert restored._language_name == "de"
    assert restored._qwen_align is True
    assert restored._provider_words is True
    assert restored._segments_from_provider_words is True


def test_words_labeled_after_serialization_are_labeled_in_word_segments_too():
    """In Split mode, the Result is passed from the alignment to the
    diarization through Ray, and only the words of the segments are labeled there."""
    from app.speakers import SpeakerTurns, assign_speakers

    word = {"word": "hallo", "start": 0.0, "end": 1.0}
    segment = {"start": 0.0, "end": 1.0, "text": "hallo", "words": [word]}
    result = Result(payload={"segments": [segment], "word_segments": [word]})

    received = pickle.loads(pickle.dumps(result))
    assign_speakers(SpeakerTurns([(0.0, 1.0, "SPEAKER_00")]), received.payload)

    assert received.payload["word_segments"][0]["speaker"] == "SPEAKER_00"


@pytest.mark.parametrize("params,expected_stage,expected_task", [
    ({"task": "transcribe"}, "pipeline", "transcribe"),
    ({"task": "diarize"}, "diarize", "diarize"),
])
def test_replicate_ingress_delegates_to_the_pipeline_handle(
        serve_modules, params, expected_stage, expected_task):
    served = Result(
        payload={
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
            "word_segments": [],
        },
        speaker_embeddings={"SPEAKER_00": [0.5]},
        diarization_status={"status": "ok"},
        alignment_status={"status": "ok", "source": "provider"},
        _asr_backend="external",
        _provider_words=True,
    )
    handle = FakePipelineHandle(lambda audio, request: served)
    ingress = serve_modules.serve_app.ASRIngress(pipeline_handle=handle)
    events = []

    result = asyncio.run(ingress._run_stages("audio.s16", params, events.append))

    assert events == [expected_stage]
    assert isinstance(result, Result)
    assert result.payload == served.payload
    assert result.speaker_embeddings == served.speaker_embeddings
    assert result.diarization_status == served.diarization_status
    assert result.alignment_status == served.alignment_status
    assert result._asr_backend == "external"
    assert result._provider_words is True
    assert ingress._stage_calls == {"pipeline": 0}
    assert len(handle.run.calls) == 1
    args, kwargs = handle.run.calls[0]
    assert kwargs == {}
    assert args[0] == "audio.s16"
    request = args[1]
    assert isinstance(request, PipelineRequest)
    assert request == PipelineRequest(task=expected_task)
    assert handle.ping.calls == []


def test_asr_endpoint_through_a_replicate_pipeline_handle_keeps_behavior(
        serve_modules):
    served = Result(
        payload={
            "language": "en",
            "segments": [{
                "start": 0.0,
                "end": 1.0,
                "text": "hello",
                "speaker": "SPEAKER_00",
            }],
            "word_segments": [],
        },
        speaker_embeddings={"SPEAKER_00": [0.5]},
        diarization_status={"status": "ok"},
        alignment_status={"status": "ok"},
    )
    handle = FakePipelineHandle(lambda audio, request: served)
    ingress = serve_modules.serve_app.ASRIngress(pipeline_handle=handle)
    app = _bound_app(serve_modules.serve_app.fastapi_app, ingress)

    async def scenario():
        async with _client(app) as client:
            return await client.post(
                "/asr",
                params={
                    "model": "tiny",
                    "task": "transcribe",
                    "language": "en",
                    "initial_prompt": "prompt",
                    "hotwords": "hotword",
                    "word_timestamps": "false",
                    "output_format": "json",
                    "num_speakers": "2",
                    "min_speakers": "1",
                    "max_speakers": "3",
                    "return_speaker_embeddings": "true",
                },
                files={"audio_file": ("a.wav", _wav(), "audio/wav")},
            )

    response = asyncio.run(scenario())

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["language"] == "en"
    assert body["segments"][0]["text"] == "hello"
    assert body["segments"][0]["speaker"] == "SPEAKER_00"
    assert body["speaker_embeddings"] == {"SPEAKER_00": [0.5]}
    assert body["diarization"] == {"status": "ok"}
    assert body["alignment"] == {"status": "ok"}
    assert response.headers["X-Diarization-Status"] == "ok"
    assert len(handle.run.calls) == 1
    args, _ = handle.run.calls[0]
    assert isinstance(args[0], str)
    assert args[1] == PipelineRequest(
        model="tiny",
        language="en",
        task="transcribe",
        initial_prompt="prompt",
        hotwords="hotword",
        word_timestamps=False,
        should_diarize=True,
        num_speakers=2,
        min_speakers=1,
        max_speakers=3,
        return_speaker_embeddings=True,
    )


def test_openai_endpoints_through_a_replicate_pipeline_handle_keep_behavior(
        serve_modules):
    served = Result(payload={
        "language": "en",
        "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
        "word_segments": [{"word": "hello", "start": 0.0, "end": 1.0}],
    })
    handle = FakePipelineHandle(lambda audio, request: served)
    ingress = serve_modules.serve_app.ASRIngress(pipeline_handle=handle)
    app = _bound_app(serve_modules.serve_app.fastapi_app, ingress)

    async def scenario():
        async with _client(app) as client:
            verbose = await client.post(
                "/v1/audio/transcriptions",
                data={
                    "model": "tiny",
                    "response_format": "verbose_json",
                    "prompt": "context",
                },
                files=[
                    ("file", ("a.wav", _wav(), "audio/wav")),
                    ("timestamp_granularities[]", (None, "word")),
                ],
            )
            translated = await client.post(
                "/v1/audio/translations",
                data={"model": "tiny", "response_format": "json"},
                files={"file": ("a.wav", _wav(), "audio/wav")},
            )
            return verbose, translated

    verbose, translated = asyncio.run(scenario())

    assert verbose.status_code == 200, verbose.text
    verbose_body = verbose.json()
    assert verbose_body["text"] == "hello"
    assert verbose_body["words"][0]["word"] == "hello"
    assert verbose_body["segments"] == []

    assert translated.status_code == 200, translated.text
    assert translated.json() == {"text": "hello"}

    assert len(handle.run.calls) == 2
    first_request = handle.run.calls[0][0][1]
    assert first_request == PipelineRequest(
        model="tiny",
        language=None,
        task="transcribe",
        hotwords="context",
        word_timestamps=True,
        should_diarize=False,
    )
    second_request = handle.run.calls[1][0][1]
    assert second_request == PipelineRequest(
        model="tiny",
        language=None,
        task="translate",
        hotwords=None,
        word_timestamps=False,
        should_diarize=False,
    )


def test_async_job_through_a_replicate_pipeline_handle_keeps_behavior(
        serve_modules):
    served = Result(
        payload={
            "language": "en",
            "segments": [{
                "start": 0.0,
                "end": 1.0,
                "text": "hello",
                "speaker": "SPEAKER_00",
            }],
            "word_segments": [],
        },
        speaker_embeddings={"SPEAKER_00": [0.5]},
        diarization_status={"status": "ok"},
        alignment_status={"status": "ok"},
    )
    handle = FakePipelineHandle(lambda audio, request: served)
    ingress = serve_modules.serve_app.ASRIngress(pipeline_handle=handle)
    app = _bound_app(serve_modules.serve_app.fastapi_app, ingress)

    async def scenario():
        async with _client(app) as client:
            submitted = await client.post(
                "/jobs",
                params={
                    "model": "tiny",
                    "word_timestamps": "false",
                },
                files={"audio_file": ("a.wav", _wav(), "audio/wav")},
            )
            assert submitted.status_code == 202, submitted.text
            job_id = submitted.json()["job_id"]
            for _ in range(250):
                response = await client.get(
                    f"/jobs/{job_id}/result",
                    params={"output_format": "json"},
                )
                if response.status_code != 202:
                    return job_id, response
                await asyncio.sleep(0.02)
            raise AssertionError("the job did not finish")

    job_id, response = asyncio.run(scenario())

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["segments"][0]["text"] == "hello"
    assert body["diarization"] == {"status": "ok"}
    assert body["alignment"] == {"status": "ok"}
    assert response.headers["X-Diarization-Status"] == "ok"
    assert len(handle.run.calls) == 1
    request = handle.run.calls[0][0][1]
    assert request == PipelineRequest(
        model="tiny",
        language=None,
        task="transcribe",
        word_timestamps=False,
        should_diarize=True,
    )
    stored = json.loads(
        (serve_modules.job_dir / job_id / "result.json").read_text()
    )
    assert set(stored) == {"result", "speaker_embeddings"}
    assert stored["result"]["_diarization"] == {"status": "ok"}
    assert stored["result"]["_alignment"] == {"status": "ok"}
    assert stored["speaker_embeddings"] == {"SPEAKER_00": [0.5]}


def test_replicate_deployment_keeps_its_capacity_and_health_options(serve_modules):
    deployments = serve_modules.serve_deployments
    options = deployments.FullPipelineDeployment._deployment_options

    assert options["num_replicas"] == deployments.NUM_GPU_REPLICAS
    assert options["ray_actor_options"] == {
        "num_gpus": deployments._FULL_PIPELINE_GPUS,
    }
    assert options["max_ongoing_requests"] == deployments.PIPELINE_MAX_ONGOING_REQUESTS
    assert options["health_check_period_s"] == 30
    assert options["health_check_timeout_s"] == 300
