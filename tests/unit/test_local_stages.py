"""The local-stage adapter calls the local Pipeline stages with a Result."""

import asyncio

from app.local_stages import LocalStageExecutor
from app.pipeline_run import PipelineRequest, Result

AUDIO = object()


def run(coro):
    return asyncio.run(coro)


def test_transcribe_passes_the_request_and_returns_the_stage_result():
    calls = []
    transcript = Result(payload={"language": "de", "segments": []})

    def transcribe(audio, **kwargs):
        calls.append((audio, kwargs))
        return transcript

    request = PipelineRequest(
        model="medium",
        language="de",
        task="translate",
        initial_prompt="context",
        hotwords="word",
        word_timestamps=False,
        should_diarize=False,
    )
    executor = LocalStageExecutor(transcribe=transcribe)

    result = run(executor.transcribe(AUDIO, request, True))

    assert result is transcript
    assert calls == [(AUDIO, {
        "model_name": "medium",
        "language": "de",
        "task": "translate",
        "initial_prompt": "context",
        "hotwords": "word",
        "need_word_timestamps": True,
    })]


def test_align_passes_the_result_and_returns_the_stage_result():
    calls = []
    transcript = Result(payload={"language": "en", "segments": []})
    aligned = Result(payload={"language": "en", "segments": [],
                              "word_segments": []})

    def align(audio, result):
        calls.append((audio, result))
        return aligned

    executor = LocalStageExecutor(align=align)

    result = run(executor.align(AUDIO, transcript))

    assert result is aligned
    assert calls == [(AUDIO, transcript)]


def test_diarize_passes_the_result_and_speaker_parameters():
    calls = []
    transcript = Result(payload={"language": "en", "segments": []})
    diarized = Result(
        payload={"language": "en", "segments": []},
        speaker_embeddings={"SPEAKER_00": [1.0]},
    )

    def diarize(audio, result, **kwargs):
        calls.append((audio, result, kwargs))
        return diarized

    request = PipelineRequest(
        num_speakers=2,
        min_speakers=1,
        max_speakers=4,
        return_speaker_embeddings=True,
    )
    executor = LocalStageExecutor(diarize=diarize)

    result = run(executor.diarize(AUDIO, transcript, request))

    assert result is diarized
    assert calls == [(AUDIO, transcript, {
        "num_speakers": 2,
        "min_speakers": 1,
        "max_speakers": 4,
        "return_speaker_embeddings": True,
    })]


def test_the_default_executor_calls_the_local_pipeline_stages(monkeypatch):
    from app import pipeline

    calls = []
    transcript = Result(payload={"language": "en", "segments": []})

    def transcribe(audio, **kwargs):
        calls.append(("transcribe", audio, kwargs))
        return transcript

    def align(audio, result):
        calls.append(("align", audio, result))
        return result

    def diarize(audio, result, **kwargs):
        calls.append(("diarize", audio, result, kwargs))
        return result

    monkeypatch.setattr(pipeline, "transcribe", transcribe)
    monkeypatch.setattr(pipeline, "align", align)
    monkeypatch.setattr(pipeline, "diarize", diarize)
    executor = LocalStageExecutor()
    request = PipelineRequest(model="tiny")

    run(executor.transcribe(AUDIO, request, False))
    run(executor.align(AUDIO, transcript))
    run(executor.diarize(AUDIO, transcript, request))

    assert [call[0] for call in calls] == ["transcribe", "align", "diarize"]
    assert calls[0][2]["model_name"] == "tiny"
    assert calls[1][2] is transcript
    assert calls[2][2] is transcript
