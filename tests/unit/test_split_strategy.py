"""The Split strategy runs the planner with Ray stage handles and Results."""

import asyncio
import json

import numpy as np

from app.pipeline_run import Result
from test_replicate_strategy import (
    _FakeRemoteMethod,
    _bound_app,
    _client,
    _wav,
    serve_modules,  # noqa: F401  (fixture)
)

AUDIO = np.zeros(1600, dtype=np.float32)


class FakeStageHandle:
    def __init__(self, method_name, func):
        setattr(self, method_name, _FakeRemoteMethod(func))
        self.ping = _FakeRemoteMethod(lambda: {
            "stage": method_name,
            "ready": True,
            "busy": False,
            "loaded_models": [],
        })


def _handles(transcribe, align=None, diarize=None):
    return (
        FakeStageHandle("transcribe", transcribe),
        FakeStageHandle("align", align or (lambda audio, result: result)),
        FakeStageHandle("diarize", diarize or (lambda audio, result, **kw: result)),
    )


def _result_with_speaker(result, speaker_embeddings=True):
    result.payload["segments"][0]["speaker"] = "SPEAKER_00"
    result.speaker_embeddings = (
        {"SPEAKER_00": [0.5]} if speaker_embeddings else None
    )
    result.diarization_status = {"status": "ok"}
    return result


def test_split_ingress_runs_the_planner_and_accounts_each_stage_call(
        serve_modules):
    holder = {}
    calls = []
    active_calls = []

    def transcribe(audio, model_name=None, language=None, task="transcribe",
                   initial_prompt=None, hotwords=None,
                   need_word_timestamps=False):
        calls.append(("whisper", audio, {
            "model_name": model_name,
            "language": language,
            "task": task,
            "initial_prompt": initial_prompt,
            "hotwords": hotwords,
            "need_word_timestamps": need_word_timestamps,
        }))
        active_calls.append(dict(holder["ingress"]._stage_calls))
        return Result(payload={
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
        })

    def align(audio, result):
        calls.append(("align", audio, result))
        active_calls.append(dict(holder["ingress"]._stage_calls))
        result.alignment_status = {"status": "ok"}
        result.payload["word_segments"] = [
            {"word": "hello", "start": 0.0, "end": 1.0},
        ]
        return result

    def diarize(audio, result, num_speakers=None, min_speakers=None,
                max_speakers=None, return_speaker_embeddings=False):
        calls.append(("diarize", audio, result, {
            "num_speakers": num_speakers,
            "min_speakers": min_speakers,
            "max_speakers": max_speakers,
            "return_speaker_embeddings": return_speaker_embeddings,
        }))
        active_calls.append(dict(holder["ingress"]._stage_calls))
        return _result_with_speaker(result)

    whisper, align_handle, diarize_handle = _handles(transcribe, align, diarize)
    ingress = serve_modules.serve_app.ASRIngress(
        whisper_handle=whisper,
        align_handle=align_handle,
        diarize_handle=diarize_handle,
    )
    holder["ingress"] = ingress
    events = []
    params = {
        "model": "tiny",
        "language": "en",
        "task": "transcribe",
        "initial_prompt": "prompt",
        "hotwords": "hotword",
        "word_timestamps": True,
        "should_diarize": True,
        "num_speakers": 2,
        "min_speakers": 1,
        "max_speakers": 3,
        "return_speaker_embeddings": True,
    }

    result = asyncio.run(ingress._run_stages("audio.s16", params, events.append))

    assert events == ["whisper", "align", "diarize"]
    assert [call[0] for call in calls] == ["whisper", "align", "diarize"]
    assert calls[0][1:] == ("audio.s16", {
        "model_name": "tiny",
        "language": "en",
        "task": "transcribe",
        "initial_prompt": "prompt",
        "hotwords": "hotword",
        "need_word_timestamps": True,
    })
    assert calls[1][1] == "audio.s16"
    assert isinstance(calls[1][2], Result)
    assert calls[1][2].payload["segments"][0]["text"] == "hello"
    assert calls[2][1] == "audio.s16"
    assert isinstance(calls[2][2], Result)
    assert calls[2][3] == {
        "num_speakers": 2,
        "min_speakers": 1,
        "max_speakers": 3,
        "return_speaker_embeddings": True,
    }
    assert active_calls == [
        {"whisper": 1, "align": 0, "diarize": 0},
        {"whisper": 0, "align": 1, "diarize": 0},
        {"whisper": 0, "align": 0, "diarize": 1},
    ]
    assert ingress._stage_calls == {"whisper": 0, "align": 0, "diarize": 0}
    assert isinstance(result, Result)
    assert result.payload == {
        "language": "en",
        "segments": [{"start": 0.0, "end": 1.0, "text": "hello",
                      "speaker": "SPEAKER_00"}],
        "word_segments": [{"word": "hello", "start": 0.0, "end": 1.0}],
    }
    assert result.speaker_embeddings == {"SPEAKER_00": [0.5]}
    assert result.diarization_status == {"status": "ok"}
    assert result.alignment_status == {"status": "ok"}


def test_split_provider_words_skip_align_and_cleanup_keeps_speakers(
        serve_modules):
    words = [
        {"word": "a", "start": 0.0, "end": 0.5},
        {"word": "b", "start": 0.5, "end": 1.0},
    ]
    transcript = Result(
        payload={
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "a b",
                          "words": [dict(word) for word in words]}],
            "word_segments": [dict(word) for word in words],
        },
        _asr_backend="external",
        _provider_words=True,
        _segments_from_provider_words=True,
    )

    def transcribe(audio, **kwargs):
        return transcript

    def align(audio, result):
        raise AssertionError("provider words must not call the align handle")

    def diarize(audio, result, **kwargs):
        result.payload["segments"][0]["speaker"] = "SPEAKER_00"
        result.diarization_status = {"status": "ok"}
        return result

    whisper, align_handle, diarize_handle = _handles(transcribe, align, diarize)
    ingress = serve_modules.serve_app.ASRIngress(
        whisper_handle=whisper,
        align_handle=align_handle,
        diarize_handle=diarize_handle,
    )
    events = []

    result = asyncio.run(ingress._run_stages("audio.s16", {
        "model": "tiny",
        "word_timestamps": False,
        "should_diarize": True,
    }, events.append))

    assert events == ["whisper", "diarize"]
    assert len(whisper.transcribe.calls) == 1
    assert align_handle.align.calls == []
    assert len(diarize_handle.diarize.calls) == 1
    assert result.alignment_status == {"status": "ok", "source": "provider"}
    assert result.diarization_status == {"status": "ok"}
    assert result.payload == {
        "language": "en",
        "segments": [{"start": 0.0, "end": 1.0, "text": "a b",
                      "speaker": "SPEAKER_00"}],
    }
    assert "word_segments" not in result.payload


def test_split_diarize_task_reports_only_diarize_and_runs_only_that_stage(
        serve_modules):
    calls = []

    def transcribe(audio, **kwargs):
        raise AssertionError("task=diarize must not call the whisper handle")

    def align(audio, result):
        raise AssertionError("task=diarize must not call the align handle")

    def diarize(audio, result, **kwargs):
        calls.append((audio, result, kwargs))
        return Result(
            payload={"task": "diarize", "duration": 1.0, "turns": [
                {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
            ]},
            speaker_embeddings={"SPEAKER_00": [1.0, 2.0]},
            diarization_status={"status": "ok"},
        )

    whisper, align_handle, diarize_handle = _handles(transcribe, align, diarize)
    ingress = serve_modules.serve_app.ASRIngress(
        whisper_handle=whisper,
        align_handle=align_handle,
        diarize_handle=diarize_handle,
    )
    events = []

    result = asyncio.run(ingress._run_stages("audio.s16", {
        "task": "diarize",
        "min_speakers": 1,
        "max_speakers": 2,
        "return_speaker_embeddings": True,
    }, events.append))

    assert events == ["diarize"]
    assert whisper.transcribe.calls == []
    assert align_handle.align.calls == []
    assert len(calls) == 1
    assert calls[0][0] == "audio.s16"
    assert isinstance(calls[0][1], Result)
    assert calls[0][1].payload == {"task": "diarize"}
    assert calls[0][2] == {
        "num_speakers": None,
        "min_speakers": 1,
        "max_speakers": 2,
        "return_speaker_embeddings": True,
    }
    assert result.payload == {"task": "diarize", "duration": 1.0, "turns": [
        {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
    ]}
    assert result.speaker_embeddings == {"SPEAKER_00": [1.0, 2.0]}
    assert result.diarization_status == {"status": "ok"}


def test_split_asr_endpoint_through_stage_handles_keeps_behavior(serve_modules):
    def transcribe(audio, **kwargs):
        return Result(payload={
            "language": "en",
            "segments": [{
                "start": 0.0,
                "end": 1.0,
                "text": "hello",
            }],
        })

    def align(audio, result):
        result.alignment_status = {"status": "ok"}
        result.payload["word_segments"] = [
            {"word": "hello", "start": 0.0, "end": 1.0},
        ]
        return result

    def diarize(audio, result, **kwargs):
        result.alignment_status = result.alignment_status or {"status": "ok"}
        return _result_with_speaker(result)

    whisper, align_handle, diarize_handle = _handles(transcribe, align, diarize)
    ingress = serve_modules.serve_app.ASRIngress(
        whisper_handle=whisper,
        align_handle=align_handle,
        diarize_handle=diarize_handle,
    )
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
                    "word_timestamps": "true",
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
    assert len(whisper.transcribe.calls) == 1
    assert len(align_handle.align.calls) == 1
    assert len(diarize_handle.diarize.calls) == 1
    assert ingress._stage_calls == {"whisper": 0, "align": 0, "diarize": 0}


def test_split_asr_diarize_task_through_stage_handles_keeps_behavior(
        serve_modules, monkeypatch):
    import app.pipeline as pipeline
    monkeypatch.setattr(pipeline, "diarization_available", lambda: True)

    def transcribe(audio, **kwargs):
        raise AssertionError("task=diarize must not call the whisper handle")

    def align(audio, result):
        raise AssertionError("task=diarize must not call the align handle")

    def diarize(audio, result, **kwargs):
        return Result(
            payload={"task": "diarize", "duration": 12.0, "turns": [
                {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
            ]},
            speaker_embeddings={"SPEAKER_00": [0.5]},
            diarization_status={"status": "ok"},
        )

    whisper, align_handle, diarize_handle = _handles(transcribe, align, diarize)
    ingress = serve_modules.serve_app.ASRIngress(
        whisper_handle=whisper,
        align_handle=align_handle,
        diarize_handle=diarize_handle,
    )
    app = _bound_app(serve_modules.serve_app.fastapi_app, ingress)

    async def scenario():
        async with _client(app) as client:
            return await client.post(
                "/asr",
                params={
                    "task": "diarize",
                    "output_format": "json",
                    "return_speaker_embeddings": "true",
                },
                files={"audio_file": ("a.wav", _wav(), "audio/wav")},
            )

    response = asyncio.run(scenario())

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["task"] == "diarize"
    assert body["duration"] == 12.0
    assert body["turns"] == [
        {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
    ]
    assert body["speaker_embeddings"] == {"SPEAKER_00": [0.5]}
    assert body["diarization"] == {"status": "ok"}
    assert response.headers["X-Diarization-Status"] == "ok"
    assert whisper.transcribe.calls == []
    assert align_handle.align.calls == []
    assert len(diarize_handle.diarize.calls) == 1
    assert ingress._stage_calls == {"whisper": 0, "align": 0, "diarize": 0}


def test_split_openai_endpoints_through_stage_handles_keep_behavior(
        serve_modules):
    def transcribe(audio, **kwargs):
        return Result(payload={
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
        })

    def align(audio, result):
        result.alignment_status = {"status": "ok"}
        result.payload["word_segments"] = [
            {"word": "hello", "start": 0.0, "end": 1.0},
        ]
        return result

    def diarize(audio, result, **kwargs):
        raise AssertionError("OpenAI endpoints must not diarize")

    whisper, align_handle, diarize_handle = _handles(transcribe, align, diarize)
    ingress = serve_modules.serve_app.ASRIngress(
        whisper_handle=whisper,
        align_handle=align_handle,
        diarize_handle=diarize_handle,
    )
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

    assert len(whisper.transcribe.calls) == 2
    first_args, first_kwargs = whisper.transcribe.calls[0]
    assert first_kwargs == {
        "model_name": "tiny",
        "language": None,
        "task": "transcribe",
        "initial_prompt": None,
        "hotwords": "context",
        "need_word_timestamps": True,
    }
    second_args, second_kwargs = whisper.transcribe.calls[1]
    assert second_kwargs == {
        "model_name": "tiny",
        "language": None,
        "task": "translate",
        "initial_prompt": None,
        "hotwords": None,
        "need_word_timestamps": False,
    }
    assert len(align_handle.align.calls) == 1
    assert diarize_handle.diarize.calls == []
    assert ingress._stage_calls == {"whisper": 0, "align": 0, "diarize": 0}


def test_split_async_job_emits_exact_stage_progress_and_stores_result(
        serve_modules):
    whisper_result = Result(payload={
        "language": "en",
        "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
    })

    async def scenario():
        entered = {name: asyncio.Event()
                   for name in ("whisper", "align", "diarize")}
        release = {name: asyncio.Event()
                   for name in ("whisper", "align", "diarize")}
        calls = {"whisper": 0, "align": 0, "diarize": 0}

        async def transcribe(audio, **kwargs):
            calls["whisper"] += 1
            entered["whisper"].set()
            await release["whisper"].wait()
            return whisper_result

        async def align(audio, result):
            calls["align"] += 1
            entered["align"].set()
            await release["align"].wait()
            result.alignment_status = {"status": "ok"}
            result.payload["word_segments"] = []
            return result

        async def diarize(audio, result, **kwargs):
            calls["diarize"] += 1
            entered["diarize"].set()
            await release["diarize"].wait()
            return _result_with_speaker(result)

        whisper, align_handle, diarize_handle = _handles(
            transcribe, align, diarize)
        ingress = serve_modules.serve_app.ASRIngress(
            whisper_handle=whisper,
            align_handle=align_handle,
            diarize_handle=diarize_handle,
        )
        app = _bound_app(serve_modules.serve_app.fastapi_app, ingress)
        async with _client(app) as client:
            submitted = await client.post(
                "/jobs",
                params={"model": "tiny", "word_timestamps": "true"},
                files={"audio_file": ("a.wav", _wav(), "audio/wav")},
            )
            assert submitted.status_code == 202, submitted.text
            job_id = submitted.json()["job_id"]
            stages = []
            for stage in ("whisper", "align", "diarize"):
                await asyncio.wait_for(entered[stage].wait(), timeout=5)
                status = await client.get(f"/jobs/{job_id}")
                assert status.status_code == 200, status.text
                stages.append(status.json()["progress"]["stage"])
                release[stage].set()
            for _ in range(250):
                response = await client.get(
                    f"/jobs/{job_id}/result",
                    params={"output_format": "json"},
                )
                if response.status_code != 202:
                    break
                await asyncio.sleep(0.02)
            else:
                raise AssertionError("the job did not finish")
            return job_id, stages, response, calls

    job_id, stages, response, calls = asyncio.run(scenario())

    assert stages == ["whisper", "align", "diarize"]
    assert calls == {"whisper": 1, "align": 1, "diarize": 1}
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["segments"][0]["text"] == "hello"
    assert body["segments"][0]["speaker"] == "SPEAKER_00"
    assert body["diarization"] == {"status": "ok"}
    assert body["alignment"] == {"status": "ok"}
    assert response.headers["X-Diarization-Status"] == "ok"
    stored = json.loads(
        (serve_modules.job_dir / job_id / "result.json").read_text()
    )
    assert set(stored) == {"result", "speaker_embeddings"}
    assert stored["result"]["_diarization"] == {"status": "ok"}
    assert stored["result"]["_alignment"] == {"status": "ok"}
    assert stored["speaker_embeddings"] == {"SPEAKER_00": [0.5]}


def test_split_deployments_keep_capacity_batch_and_health_options(
        serve_modules):
    deployments = serve_modules.serve_deployments

    assert deployments.WHISPER_BATCH_SIZE == 4
    assert deployments.ALIGN_BATCH_SIZE == 8
    assert deployments.DIARIZE_BATCH_SIZE == 2
    assert deployments.STAGE_MAX_ONGOING_REQUESTS == 2
    assert deployments.WHISPER_GPU_FRACTION == 0.5
    assert deployments.ALIGN_GPU_FRACTION == 0.3
    assert deployments.DIARIZE_GPU_FRACTION == 0.2

    for cls, replicas, gpu in (
        (deployments.WhisperDeployment, deployments.WHISPER_NUM_REPLICAS,
         deployments.WHISPER_GPU_FRACTION),
        (deployments.AlignDeployment, deployments.ALIGN_NUM_REPLICAS,
         deployments.ALIGN_GPU_FRACTION),
        (deployments.DiarizeDeployment, deployments.DIARIZE_NUM_REPLICAS,
         deployments.DIARIZE_GPU_FRACTION),
    ):
        options = cls._deployment_options
        assert options["num_replicas"] == replicas
        assert options["ray_actor_options"] == {"num_gpus": gpu}
        assert options["max_ongoing_requests"] == (
            deployments.STAGE_MAX_ONGOING_REQUESTS)
        assert options["health_check_period_s"] == 30
        assert options["health_check_timeout_s"] == 300


def test_split_stage_deployments_exchange_result_objects(serve_modules,
                                                         monkeypatch):
    import torch
    deployments = serve_modules.serve_deployments
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1, raising=False)
    monkeypatch.setattr(torch, "set_num_threads", lambda _n: None, raising=False)
    monkeypatch.setattr(
        deployments, "preload_whisper_model", lambda where="startup": None)
    monkeypatch.setattr(
        deployments, "preload_diarization_pipeline", lambda where="startup": False)

    calls = []
    transcript = Result(payload={
        "language": "en",
        "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
    })
    aligned = Result(
        payload={
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
            "word_segments": [{"word": "hello", "start": 0.0, "end": 1.0}],
        },
        alignment_status={"status": "ok"},
    )
    diarized = Result(
        payload={
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello",
                          "speaker": "SPEAKER_00"}],
            "word_segments": [{"word": "hello", "start": 0.0, "end": 1.0}],
        },
        speaker_embeddings={"SPEAKER_00": [0.5]},
        diarization_status={"status": "ok"},
    )

    def transcribe(audio, **kwargs):
        calls.append(("transcribe", audio, kwargs))
        return transcript

    def align(audio, result):
        calls.append(("align", audio, result))
        assert isinstance(result, Result)
        return aligned

    def diarize(audio, result, **kwargs):
        calls.append(("diarize", audio, result, kwargs))
        assert isinstance(result, Result)
        return diarized

    monkeypatch.setattr(deployments, "_transcribe", transcribe)
    monkeypatch.setattr(deployments, "_align", align)
    monkeypatch.setattr(deployments, "_diarize", diarize)

    whisper = deployments.WhisperDeployment()
    align_deployment = deployments.AlignDeployment()
    diarize_deployment = deployments.DiarizeDeployment()

    whisper_result = asyncio.run(whisper.transcribe_batch(
        [AUDIO], ["tiny"], ["en"], ["transcribe"], ["prompt"], ["hotword"],
        [True],
    ))
    align_result = asyncio.run(align_deployment.align_batch(
        [AUDIO], [transcript],
    ))
    diarized_result = asyncio.run(diarize_deployment.diarize_batch(
        [AUDIO], [transcript], [2], [1], [3], [True],
    ))

    assert whisper_result == [transcript]
    assert align_result == [aligned]
    assert diarized_result == [diarized]
    assert [call[0] for call in calls] == ["transcribe", "align", "diarize"]
    assert calls[0][1] is AUDIO
    assert calls[0][2] == {
        "model_name": "tiny",
        "language": "en",
        "task": "transcribe",
        "initial_prompt": "prompt",
        "hotwords": "hotword",
        "need_word_timestamps": True,
    }
    assert calls[1][1] is AUDIO
    assert calls[1][2] is transcript
    assert calls[2][1] is AUDIO
    assert calls[2][2] is transcript
    assert calls[2][3] == {
        "num_speakers": 2,
        "min_speakers": 1,
        "max_speakers": 3,
        "return_speaker_embeddings": True,
    }
    assert whisper.check_health() is None
    assert diarize_deployment.check_health() is None
    assert asyncio.run(align_deployment.ping())["stage"] == "align"
