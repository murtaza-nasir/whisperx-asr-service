"""The Pipeline planner and Result contract, without ML packages or Ray."""

import asyncio
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from app import cancellation, pipeline_run
from app.pipeline_run import PipelineRequest, Result, decode_result, encode_result


AUDIO = "decoded audio"


def run(request, executor, on_stage=None):
    return asyncio.run(
        pipeline_run.run_pipeline(AUDIO, request, executor, on_stage=on_stage)
    )


class FakeExecutor:
    """Records the stages the planner runs and returns canned Results."""

    def __init__(self, transcript=None, aligned=None, diarized=None,
                 failures=None, events=None):
        self.calls = []
        self.events = [] if events is None else events
        self.transcript = transcript or Result(payload={
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
        })
        self.aligned = aligned
        self.diarized = diarized
        self.failures = failures or {}
        self.seen_by_diarize = None

    async def transcribe(self, audio, request, need_word_timestamps):
        self.calls.append(("transcribe", {
            "audio": audio,
            "request": request,
            "need_word_timestamps": need_word_timestamps,
        }))
        self.events.append("call:transcribe")
        if "transcribe" in self.failures:
            raise self.failures["transcribe"]
        return self.transcript

    async def align(self, audio, result):
        self.calls.append(("align", {"audio": audio, "result": result}))
        self.events.append("call:align")
        if "align" in self.failures:
            raise self.failures["align"]
        if self.aligned is not None:
            return self.aligned
        result.alignment_status = {"status": "ok"}
        return result

    async def diarize(self, audio, result, request):
        self.calls.append(("diarize", {
            "audio": audio,
            "result": result,
            "request": request,
        }))
        self.events.append("call:diarize")
        self.seen_by_diarize = copy.deepcopy(result.payload)
        if "diarize" in self.failures:
            raise self.failures["diarize"]
        if self.diarized is not None:
            return self.diarized
        result.diarization_status = {"status": "ok"}
        return result


def test_a_diarize_task_runs_only_diarization():
    turns = Result(
        payload={"task": "diarize", "duration": 1.0, "turns": [
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
        ]},
        speaker_embeddings={"SPEAKER_00": [1.0, 2.0]},
        diarization_status={"status": "ok"},
    )
    events = []
    executor = FakeExecutor(diarized=turns, events=events)

    result = run(
        PipelineRequest(task="diarize", min_speakers=1, max_speakers=2,
                        return_speaker_embeddings=True),
        executor,
        on_stage=lambda name: events.append(f"stage:{name}"),
    )

    assert result is turns
    assert [name for name, _ in executor.calls] == ["diarize"]
    assert events == ["stage:diarize", "call:diarize"]
    initial = executor.calls[0][1]["result"]
    assert isinstance(initial, Result)
    assert initial.payload == {"task": "diarize"}
    assert result.diarization_status == {"status": "ok"}
    assert result.speaker_embeddings == {"SPEAKER_00": [1.0, 2.0]}
    assert result.alignment_status is None
    assert "task" in result.payload


def test_pipeline_request_carries_the_execution_parameters():
    request = PipelineRequest(
        model="large-v3",
        language="de",
        task="translate",
        initial_prompt="hallo",
        hotwords="welt",
        word_timestamps=False,
        should_diarize=True,
        num_speakers=2,
        min_speakers=1,
        max_speakers=3,
        return_speaker_embeddings=True,
    )
    assert request.model == "large-v3"
    assert request.language == "de"
    assert request.task == "translate"
    assert request.initial_prompt == "hallo"
    assert request.hotwords == "welt"
    assert request.word_timestamps is False
    assert request.should_diarize is True
    assert request.num_speakers == 2
    assert request.min_speakers == 1
    assert request.max_speakers == 3
    assert request.return_speaker_embeddings is True
    assert PipelineRequest().task == "transcribe"
    assert PipelineRequest().word_timestamps is True
    assert PipelineRequest().should_diarize is True


def test_the_module_imports_without_ml_or_ray_packages():
    root = Path(__file__).resolve().parents[2]
    code = """
import sys
BLOCKED = {
    "torch", "whisperx", "faster_whisper", "transformers", "pyannote",
    "ray", "numpy",
}
class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked import: {name}")
        return None
sys.meta_path.insert(0, Blocker())
import app.pipeline_run
assert not any(key.split(".")[0] in BLOCKED for key in sys.modules)
print("imported")
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.strip() == "imported"


@pytest.mark.parametrize("word_timestamps,should_diarize,expected", [
    (True, False, True),
    (True, True, True),
    (False, True, True),
    (False, False, False),
])
def test_transcription_gets_the_word_timestamp_need_flag(
        word_timestamps, should_diarize, expected):
    executor = FakeExecutor()
    run(PipelineRequest(word_timestamps=word_timestamps,
                        should_diarize=should_diarize), executor)
    assert executor.calls[0][0] == "transcribe"
    assert executor.calls[0][1]["need_word_timestamps"] is expected


def test_alignment_runs_for_requested_words_in_stage_order():
    events = []
    executor = FakeExecutor(events=events)
    result = run(
        PipelineRequest(word_timestamps=True, should_diarize=False),
        executor,
        on_stage=lambda name: events.append(f"stage:{name}"),
    )
    assert [name for name, _ in executor.calls] == ["transcribe", "align"]
    assert events == [
        "stage:whisper", "call:transcribe",
        "stage:align", "call:align",
    ]
    assert result.alignment_status == {"status": "ok"}
    assert result.diarization_status is None


def test_diarization_runs_after_alignment_in_stage_order():
    events = []
    executor = FakeExecutor(events=events)
    result = run(
        PipelineRequest(word_timestamps=True, should_diarize=True),
        executor,
        on_stage=lambda name: events.append(f"stage:{name}"),
    )
    assert [name for name, _ in executor.calls] == [
        "transcribe", "align", "diarize",
    ]
    assert events == [
        "stage:whisper", "call:transcribe",
        "stage:align", "call:align",
        "stage:diarize", "call:diarize",
    ]
    assert result.alignment_status == {"status": "ok"}
    assert result.diarization_status == {"status": "ok"}


def test_no_alignment_or_diarization_when_neither_is_requested():
    events = []
    executor = FakeExecutor(events=events)
    result = run(
        PipelineRequest(word_timestamps=False, should_diarize=False),
        executor,
        on_stage=lambda name: events.append(f"stage:{name}"),
    )
    assert [name for name, _ in executor.calls] == ["transcribe"]
    assert events == ["stage:whisper", "call:transcribe"]
    assert result.alignment_status is None
    assert result.diarization_status is None


def test_whisper_diarization_does_not_align_unrequested_words():
    events = []
    executor = FakeExecutor(events=events)
    result = run(
        PipelineRequest(word_timestamps=False, should_diarize=True),
        executor,
        on_stage=lambda name: events.append(f"stage:{name}"),
    )
    assert [name for name, _ in executor.calls] == ["transcribe", "diarize"]
    assert events == [
        "stage:whisper", "call:transcribe",
        "stage:diarize", "call:diarize",
    ]
    assert result.alignment_status is None
    assert result.diarization_status == {"status": "ok"}


@pytest.mark.parametrize("facts", [
    {"_asr_backend": "qwen3"},
    {"_asr_backend": "external", "_qwen_align": True},
])
def test_qwen_and_external_results_align_internally_for_speakers(facts):
    events = []
    transcript = Result(payload={"language": "en", "segments": []}, **facts)
    executor = FakeExecutor(transcript=transcript, events=events)
    result = run(
        PipelineRequest(word_timestamps=False, should_diarize=True),
        executor,
        on_stage=lambda name: events.append(f"stage:{name}"),
    )
    assert [name for name, _ in executor.calls] == [
        "transcribe", "align", "diarize",
    ]
    assert events == [
        "stage:whisper", "call:transcribe",
        "stage:align", "call:align",
        "stage:diarize", "call:diarize",
    ]
    assert result.alignment_status == {"status": "ok"}


def test_internal_alignment_does_not_run_without_words_or_diarization():
    transcript = Result(payload={"language": "en", "segments": []},
                        _asr_backend="qwen3")
    executor = FakeExecutor(transcript=transcript)
    result = run(
        PipelineRequest(word_timestamps=False, should_diarize=False),
        executor,
    )
    assert [name for name, _ in executor.calls] == ["transcribe"]
    assert result.alignment_status is None


def provider_transcript():
    words = [
        {"word": "a", "start": 0.0, "end": 0.5},
        {"word": "b", "start": 0.5, "end": 1.0},
    ]
    return Result(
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


def test_provider_words_skip_local_alignment_and_report_the_source():
    events = []
    executor = FakeExecutor(transcript=provider_transcript(), events=events)
    result = run(
        PipelineRequest(word_timestamps=True, should_diarize=False),
        executor,
        on_stage=lambda name: events.append(f"stage:{name}"),
    )
    assert [name for name, _ in executor.calls] == ["transcribe"]
    assert events == ["stage:whisper", "call:transcribe"]
    assert result.alignment_status == {"status": "ok", "source": "provider"}
    assert result.payload["segments"][0]["words"]
    assert result.payload["word_segments"]


def test_provider_words_with_diarization_skip_the_align_stage():
    events = []
    executor = FakeExecutor(transcript=provider_transcript(), events=events)
    result = run(
        PipelineRequest(word_timestamps=False, should_diarize=True),
        executor,
        on_stage=lambda name: events.append(f"stage:{name}"),
    )
    assert [name for name, _ in executor.calls] == ["transcribe", "diarize"]
    assert events == [
        "stage:whisper", "call:transcribe",
        "stage:diarize", "call:diarize",
    ]
    assert result.alignment_status == {"status": "ok", "source": "provider"}


def test_qwen_alignment_wins_over_provider_words():
    transcript = provider_transcript()
    transcript._qwen_align = True
    events = []
    executor = FakeExecutor(transcript=transcript, events=events)
    result = run(
        PipelineRequest(word_timestamps=True, should_diarize=False),
        executor,
        on_stage=lambda name: events.append(f"stage:{name}"),
    )
    assert [name for name, _ in executor.calls] == ["transcribe", "align"]
    assert events == [
        "stage:whisper", "call:transcribe",
        "stage:align", "call:align",
    ]
    assert result.alignment_status == {"status": "ok"}


def test_unrequested_words_are_removed_after_diarization_and_speakers_kept():
    word = {"word": "hello", "start": 0.0, "end": 1.0, "score": 0.9}
    transcript = Result(
        payload={"language": "en", "segments": [
            {"start": 0.0, "end": 1.0, "text": "hello"},
        ]},
        _asr_backend="qwen3",
    )
    aligned = Result(
        payload={
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello",
                          "words": [word]}],
            "word_segments": [word],
        },
        alignment_status={"status": "ok"},
    )
    diarized = Result(
        payload={
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello",
                          "speaker": "SPEAKER_00", "words": [word]}],
            "word_segments": [word],
        },
        diarization_status={"status": "ok"},
    )
    executor = FakeExecutor(
        transcript=transcript, aligned=aligned, diarized=diarized,
    )

    result = run(
        PipelineRequest(word_timestamps=False, should_diarize=True),
        executor,
    )

    assert [name for name, _ in executor.calls] == [
        "transcribe", "align", "diarize",
    ]
    assert executor.seen_by_diarize["segments"][0]["words"] == [word]
    assert executor.seen_by_diarize["word_segments"] == [word]
    assert result is diarized
    assert result.payload["segments"] == [
        {"start": 0.0, "end": 1.0, "text": "hello",
         "speaker": "SPEAKER_00"},
    ]
    assert "word_segments" not in result.payload


def test_requested_words_stay_after_diarization():
    word = {"word": "hello", "start": 0.0, "end": 1.0, "score": 0.9}
    transcript = Result(
        payload={"language": "en", "segments": []},
        _asr_backend="qwen3",
    )
    aligned = Result(
        payload={
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello",
                          "words": [word]}],
            "word_segments": [word],
        },
        alignment_status={"status": "ok"},
    )
    diarized = Result(
        payload={
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello",
                          "speaker": "SPEAKER_00", "words": [word]}],
            "word_segments": [word],
        },
        diarization_status={"status": "ok"},
    )
    executor = FakeExecutor(
        transcript=transcript, aligned=aligned, diarized=diarized,
    )

    result = run(
        PipelineRequest(word_timestamps=True, should_diarize=True),
        executor,
    )

    assert result.payload["segments"][0]["words"] == [word]
    assert result.payload["segments"][0]["speaker"] == "SPEAKER_00"
    assert result.payload["word_segments"] == [word]


def test_internally_aligned_words_are_removed_without_words_or_diarization():
    transcript = Result(
        payload={
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hi",
                          "words": [{"word": "hi"}]}],
            "word_segments": [{"word": "hi"}],
        },
        _asr_backend="qwen3",
    )
    result = run(
        PipelineRequest(word_timestamps=False, should_diarize=False),
        FakeExecutor(transcript=transcript),
    )
    assert result.payload["segments"] == [
        {"start": 0.0, "end": 1.0, "text": "hi"},
    ]
    assert "word_segments" not in result.payload


def test_payload_has_no_hidden_backend_keys():
    transcript = Result(
        payload={
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hi"}],
            "_asr_backend": "external",
            "_language_name": "en",
            "_qwen_align": False,
            "_provider_words": True,
            "_segments_from_provider_words": True,
        },
        _asr_backend="external",
        _language_name="en",
        _provider_words=True,
        _segments_from_provider_words=True,
    )
    result = run(
        PipelineRequest(word_timestamps=True, should_diarize=False),
        FakeExecutor(transcript=transcript),
    )
    assert result.alignment_status == {"status": "ok", "source": "provider"}
    assert set(result.payload) == {"language", "segments"}


def test_legacy_status_keys_in_payload_move_to_public_fields():
    transcript = Result(payload={"language": "en", "segments": []})
    diarized = Result(payload={"language": "en", "segments": []})
    diarized.payload.update({
        "_diarization": {"status": "failed", "error": "bad audio"},
        "_alignment": {"status": "ok", "source": "provider"},
        "_asr_backend": "external",
    })
    result = run(
        PipelineRequest(word_timestamps=False, should_diarize=True),
        FakeExecutor(transcript=transcript, diarized=diarized),
    )
    assert result.diarization_status == {
        "status": "failed", "error": "bad audio",
    }
    assert result.alignment_status == {"status": "ok", "source": "provider"}
    assert result.payload == {"language": "en", "segments": []}


class StageError(RuntimeError):
    pass


STAGE_CASES = [
    ("transcribe", [
        "stage:whisper", "call:transcribe",
    ]),
    ("align", [
        "stage:whisper", "call:transcribe",
        "stage:align", "call:align",
    ]),
    ("diarize", [
        "stage:whisper", "call:transcribe",
        "stage:align", "call:align",
        "stage:diarize", "call:diarize",
    ]),
]


@pytest.mark.parametrize("stage,expected_events", STAGE_CASES)
def test_stage_errors_propagate_unchanged_and_stop_later_stages(
        stage, expected_events):
    error = StageError("stage failed")
    events = []
    executor = FakeExecutor(failures={stage: error}, events=events)
    with pytest.raises(StageError) as raised:
        run(
            PipelineRequest(word_timestamps=True, should_diarize=True),
            executor,
            on_stage=lambda name: events.append(f"stage:{name}"),
        )
    assert raised.value is error
    assert events == expected_events


@pytest.mark.parametrize("stage,expected_events", STAGE_CASES)
def test_job_cancellation_propagates_unchanged_and_stops_later_stages(
        stage, expected_events):
    error = cancellation.JobCancelled("the job was cancelled")
    events = []
    executor = FakeExecutor(failures={stage: error}, events=events)
    with pytest.raises(cancellation.JobCancelled) as raised:
        run(
            PipelineRequest(word_timestamps=True, should_diarize=True),
            executor,
            on_stage=lambda name: events.append(f"stage:{name}"),
        )
    assert raised.value is error
    assert events == expected_events


def test_task_cancellation_stops_later_stages():
    events = []
    executor = FakeExecutor(
        failures={"align": asyncio.CancelledError()},
        events=events,
    )
    with pytest.raises(asyncio.CancelledError):
        run(
            PipelineRequest(word_timestamps=True, should_diarize=True),
            executor,
            on_stage=lambda name: events.append(f"stage:{name}"),
        )
    assert events == [
        "stage:whisper", "call:transcribe",
        "stage:align", "call:align",
    ]


def test_codec_round_trip_writes_the_legacy_envelope_and_restores_fields():
    result = Result(
        payload={
            "language": "de",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hallo"}],
            "word_segments": [],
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

    stored = encode_result(result)

    assert set(stored) == {"result", "speaker_embeddings"}
    assert stored["result"] == {
        "language": "de",
        "segments": [{"start": 0.0, "end": 1.0, "text": "hallo"}],
        "word_segments": [],
        "_alignment": {"status": "ok", "source": "provider"},
        "_diarization": {"status": "ok"},
    }
    assert set(stored["result"]) == {
        "language", "segments", "word_segments", "_alignment", "_diarization",
    }
    assert set(stored["speaker_embeddings"]) == {"SPEAKER_00"}
    assert "_diarization" not in result.payload
    assert json.loads(json.dumps(stored)) == stored

    decoded = decode_result(stored)

    assert decoded.payload == result.payload
    assert decoded.speaker_embeddings == result.speaker_embeddings
    assert decoded.diarization_status == result.diarization_status
    assert decoded.alignment_status == result.alignment_status
    assert decoded._asr_backend is None
    assert decoded._language_name is None
    assert decoded._qwen_align is False
    assert decoded._provider_words is False
    assert decoded._segments_from_provider_words is False


def test_codec_omits_absent_statuses_and_keeps_the_envelope_keys():
    stored = encode_result(Result(payload={
        "language": "en",
        "segments": [],
    }))
    assert stored == {
        "result": {"language": "en", "segments": []},
        "speaker_embeddings": None,
    }

    decoded = decode_result(stored)

    assert decoded.payload == {"language": "en", "segments": []}
    assert decoded.speaker_embeddings is None
    assert decoded.diarization_status is None
    assert decoded.alignment_status is None


def test_codec_reads_a_legacy_stored_result_with_hidden_statuses():
    stored = {
        "result": {
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello",
                          "speaker": "SPEAKER_00"}],
            "_diarization": {"status": "failed", "error": "bad audio"},
            "_alignment": {"status": "ok", "source": "provider"},
        },
        "speaker_embeddings": {"SPEAKER_00": [0.5, None]},
    }

    decoded = decode_result(stored)

    assert decoded.payload == {
        "language": "en",
        "segments": [{"start": 0.0, "end": 1.0, "text": "hello",
                      "speaker": "SPEAKER_00"}],
    }
    assert decoded.diarization_status == {
        "status": "failed", "error": "bad audio",
    }
    assert decoded.alignment_status == {"status": "ok", "source": "provider"}
    assert decoded.speaker_embeddings == {"SPEAKER_00": [0.5, None]}
    assert "_diarization" in stored["result"]
    assert "_alignment" in stored["result"]


def test_codec_handles_missing_embeddings_key():
    decoded = decode_result({"result": {"language": "en"}})
    assert decoded.payload == {"language": "en"}
    assert decoded.speaker_embeddings is None
    assert decoded.diarization_status is None
    assert decoded.alignment_status is None


def test_codec_sanitizes_speaker_embeddings_for_storage():
    import numpy as np

    result = Result(
        payload={"language": "en"},
        speaker_embeddings={
            "SPEAKER_00": np.array([0.5, float("nan"), float("inf")],
                                   dtype=np.float32),
            "SPEAKER_01": [np.float32(1.25), np.float64(2.5), 3],
        },
    )

    stored = encode_result(result)

    embeddings = stored["speaker_embeddings"]
    assert embeddings == {
        "SPEAKER_00": [0.5, None, None],
        "SPEAKER_01": [1.25, 2.5, 3],
    }
    assert type(embeddings["SPEAKER_00"][0]) is float
    assert embeddings["SPEAKER_00"][1] is None
    assert json.loads(json.dumps(stored)) == stored


def test_result_payload_absorbs_hidden_keys_without_mutating_the_input():
    source = {
        "language": "en",
        "_asr_backend": "qwen3",
        "_language_name": "en",
        "_qwen_align": True,
        "_provider_words": True,
        "_segments_from_provider_words": True,
        "_diarization": {"status": "failed", "error": "bad audio"},
        "_alignment": {"status": "ok", "source": "provider"},
    }

    result = Result(payload=source)

    assert result.payload == {"language": "en"}
    assert source["_asr_backend"] == "qwen3"
    assert result.diarization_status == {
        "status": "failed", "error": "bad audio",
    }
    assert result.alignment_status == {"status": "ok", "source": "provider"}
    assert result._asr_backend == "qwen3"
    assert result._language_name == "en"
    assert result._qwen_align is True
    assert result._provider_words is True
    assert result._segments_from_provider_words is True


def test_codec_writes_public_statuses_in_legacy_place_without_mutating_payload():
    result = Result(
        payload={"language": "en"},
        diarization_status={"status": "ok"},
        alignment_status={"status": "unavailable", "error": "missing"},
    )
    result.payload["_diarization"] = {"status": "stale"}
    result.payload["_alignment"] = {"status": "stale"}

    stored = encode_result(result)

    assert stored["result"] == {
        "language": "en",
        "_alignment": {"status": "unavailable", "error": "missing"},
        "_diarization": {"status": "ok"},
    }
    assert result.payload == {
        "language": "en",
        "_diarization": {"status": "stale"},
        "_alignment": {"status": "stale"},
    }
