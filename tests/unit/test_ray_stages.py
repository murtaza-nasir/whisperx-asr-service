"""The Ray stage-handle adapter routes planner stages through call accounting."""

import asyncio

from app.pipeline_run import PipelineRequest, Result
from app.ray_stages import RayStageExecutor

AUDIO = object()


class FakeMethod:
    def __init__(self, func):
        self._func = func
        self.calls = []

    async def remote(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self._func(*args, **kwargs)


class FakeHandle:
    def __init__(self, method_name, func):
        setattr(self, method_name, FakeMethod(func))


def run(coro):
    return asyncio.run(coro)


def _call_recorder(events):
    async def call(stage, method, *args, **kwargs):
        events.append(("call", stage))
        return await method.remote(*args, **kwargs)

    return call


def test_transcribe_calls_the_whisper_handle_through_accounting():
    transcript = Result(payload={"language": "en", "segments": []})
    whisper = FakeHandle("transcribe", lambda *args, **kwargs: transcript)
    events = []
    executor = RayStageExecutor(
        whisper_handle=whisper,
        align_handle=None,
        diarize_handle=None,
        call=_call_recorder(events),
    )
    request = PipelineRequest(
        model="medium",
        language="de",
        task="translate",
        initial_prompt="context",
        hotwords="word",
        word_timestamps=False,
        should_diarize=False,
    )

    result = run(executor.transcribe(AUDIO, request, True))

    assert result is transcript
    assert events == [("call", "whisper")]
    assert whisper.transcribe.calls == [((AUDIO,), {
        "model_name": "medium",
        "language": "de",
        "task": "translate",
        "initial_prompt": "context",
        "hotwords": "word",
        "need_word_timestamps": True,
    })]


def test_align_calls_the_align_handle_through_accounting():
    transcript = Result(payload={"language": "en", "segments": []})
    aligned = Result(payload={"language": "en", "segments": []},
                     alignment_status={"status": "ok"})
    align = FakeHandle("align", lambda audio, result: aligned)
    events = []
    executor = RayStageExecutor(
        whisper_handle=None,
        align_handle=align,
        diarize_handle=None,
        call=_call_recorder(events),
    )

    result = run(executor.align(AUDIO, transcript))

    assert result is aligned
    assert events == [("call", "align")]
    assert align.align.calls == [((AUDIO, transcript), {})]


def test_diarize_calls_the_diarize_handle_with_speaker_parameters():
    transcript = Result(payload={"language": "en", "segments": []})
    diarized = Result(
        payload={"language": "en", "segments": []},
        speaker_embeddings={"SPEAKER_00": [1.0]},
        diarization_status={"status": "ok"},
    )
    diarize = FakeHandle("diarize", lambda *args, **kwargs: diarized)
    events = []
    executor = RayStageExecutor(
        whisper_handle=None,
        align_handle=None,
        diarize_handle=diarize,
        call=_call_recorder(events),
    )
    request = PipelineRequest(
        num_speakers=2,
        min_speakers=1,
        max_speakers=4,
        return_speaker_embeddings=True,
    )

    result = run(executor.diarize(AUDIO, transcript, request))

    assert result is diarized
    assert events == [("call", "diarize")]
    assert diarize.diarize.calls == [((AUDIO, transcript), {
        "num_speakers": 2,
        "min_speakers": 1,
        "max_speakers": 4,
        "return_speaker_embeddings": True,
    })]
