"""Transcription and alignment when something fails: smaller batches, the
alignment status, and the language of the file."""

import sys
import types

import numpy as np
import pytest

from app import cancellation
from app.pipeline_run import Result
from test_model_selection import fresh  # noqa: F401  (fixture)

AUDIO = np.zeros(16000, np.float32)
OOM = RuntimeError("CUDA failed with error out of memory")
AFTER_OOM = RuntimeError("parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal")


def raw_result(language="de"):
    return {"language": language, "segments": [{"text": "hallo", "start": 0.0, "end": 1.0}]}


def result(language="de"):
    return Result(payload=raw_result(language))


def aligner(p, monkeypatch, *actions):
    actions = list(actions)

    def align(segments, *args, **kwargs):
        action = actions.pop(0) if actions else None
        if isinstance(action, BaseException):
            raise action
        return {"segments": [dict(s, words=[]) for s in segments], "word_segments": []}

    monkeypatch.setattr(p, "load_align_model", lambda language: (None, {}))
    monkeypatch.setattr(p.whisperx, "align", align)


def test_the_language_is_kept_after_alignment(fresh, monkeypatch):
    p = fresh()
    aligner(p, monkeypatch)
    aligned = p.align(AUDIO, result())
    assert aligned.payload["language"] == "de"
    assert aligned.alignment_status == {"status": "ok"}


def test_a_failed_alignment_is_reported(fresh, monkeypatch):
    p = fresh()
    aligner(p, monkeypatch, ValueError("broken"))
    aligned = p.align(AUDIO, result())
    assert aligned.alignment_status == {"status": "failed", "error": "broken"}
    assert aligned.payload["segments"][0]["text"] == "hallo"


def test_a_language_without_a_model_is_unavailable(fresh, monkeypatch):
    p = fresh()
    aligner(p, monkeypatch, ValueError("No default align-model for language: xx"))
    assert p.align(AUDIO, result("xx")).alignment_status["status"] == "unavailable"


def test_alignment_is_retried_once_after_out_of_memory(fresh, monkeypatch):
    p = fresh()
    aligner(p, monkeypatch, OOM)
    assert p.align(AUDIO, result()).alignment_status == {"status": "ok"}
    aligner(p, monkeypatch, OOM, OOM)
    assert p.align(AUDIO, result()).alignment_status["status"] == "failed"


def test_a_cancel_is_not_taken_for_a_failed_alignment(fresh, monkeypatch, tmp_path):
    p = fresh()
    aligner(p, monkeypatch)
    audio = str(tmp_path / "a")
    cancellation.request(audio)
    with cancellation.watching(audio), pytest.raises(cancellation.JobCancelled):
        p.align(AUDIO, result())


class Whisper:
    preset_language = None

    def __init__(self, *failures):
        self.failures, self.sizes = list(failures), []

    def transcribe(self, audio, batch_size, **options):
        self.sizes.append(batch_size)
        self.tokenizer = "de"
        if self.failures:
            raise self.failures.pop(0)
        self.tokenizer = None
        return raw_result()


def test_transcription_is_retried_with_smaller_batches(fresh):
    p, model = fresh(), Whisper(OOM, OOM)
    assert p._transcribe_in_batches(model, AUDIO, {"batch_size": 16})["language"] == "de"
    assert model.sizes == [16, 8, 4]


def test_a_failed_file_leaves_no_language_behind(fresh):
    p, model = fresh(), Whisper(ValueError("bad"))
    with pytest.raises(ValueError):
        p._transcribe_in_batches(model, AUDIO, {"batch_size": 16})
    assert model.sizes == [16] and model.tokenizer is None


def test_the_smallest_batch_fails_for_good(fresh):
    p, model = fresh(), Whisper(*[OOM] * 9)
    with pytest.raises(RuntimeError):
        p._transcribe_in_batches(model, AUDIO, {"batch_size": 8})
    assert model.sizes == [8, 4, 2]


@pytest.mark.parametrize("module", ["app.main", "app.response_format"])
def test_the_alignment_status_is_in_the_response(fresh, module):
    import json
    fresh(module)
    from app.response_format import format_asr_response
    failed = Result(
        payload=raw_result(),
        alignment_status={"status": "failed", "error": "x"},
    )
    body = json.loads(format_asr_response(failed, "de", "json").body)
    assert body["alignment"] == {"status": "failed", "error": "x"}


def test_the_error_after_out_of_memory_is_retried_with_the_same_size(fresh):
    p, model = fresh(), Whisper(OOM, AFTER_OOM, OOM, AFTER_OOM)
    sizes, transcribe = [], model.transcribe
    model.transcribe = lambda audio, **kw: sizes.append(kw["batch_size"]) or transcribe(audio, **kw)
    assert p._transcribe_in_batches(model, AUDIO, {"batch_size": 16})["language"] == "de"
    assert sizes == [16, 8, 8, 4, 4]


def test_the_error_is_also_retried_when_an_earlier_request_ran_out_of_memory(fresh):
    p = fresh()
    assert p._transcribe_in_batches(Whisper(AFTER_OOM), AUDIO, {"batch_size": 2})["language"] == "de"
    with pytest.raises(RuntimeError, match="cudaErrorInvalidDevice"):
        p._transcribe_in_batches(Whisper(AFTER_OOM, AFTER_OOM), AUDIO, {"batch_size": 16})


def provider_result():
    words = [{"word": "a", "start": 0.0, "end": 0.5}, {"word": "b", "start": 0.6, "end": 1.0}]
    return Result(
        payload={
            "language": "en",
            "segments": [{"text": "a b", "start": 0.0, "end": 1.0,
                          "words": [dict(w) for w in words]}],
            "word_segments": list(words),
        },
        _provider_words=True,
    )


def test_provider_words_skip_local_alignment_and_report_the_source(fresh, monkeypatch):
    p = fresh()

    def forbidden(*args, **kwargs):
        raise AssertionError("local aligner must not run")

    monkeypatch.setattr(p, "load_align_model", forbidden)
    monkeypatch.setattr(p.whisperx, "align", forbidden)
    aligned = p.align(AUDIO, provider_result())
    assert aligned.alignment_status == {"status": "ok", "source": "provider"}
    assert aligned.payload["segments"][0]["words"][1]["word"] == "b"
    assert "_provider_words" not in aligned.payload


def test_the_qwen_setting_wins_over_provider_words(fresh, monkeypatch):
    p = fresh()
    calls = []
    fake_qwen = types.ModuleType("app.qwen3_backend")

    def fake_align(audio, res):
        calls.append(res)
        res.payload = {**res.payload, "_aligned_by": "qwen"}
        return res

    fake_qwen.align = fake_align
    monkeypatch.setitem(sys.modules, "app.qwen3_backend", fake_qwen)
    # `from app import qwen3_backend` reuses the package attribute when an
    # earlier test imported the real module; replace it too so the fake
    # wins regardless of test order.
    import app as app_package

    monkeypatch.setattr(app_package, "qwen3_backend", fake_qwen, raising=False)
    res = Result(payload=provider_result().payload,
                 _provider_words=True, _qwen_align=True)
    aligned = p._align_once(AUDIO, res)
    assert aligned.payload["_aligned_by"] == "qwen"
    assert calls


def test_the_planner_signals_word_need_and_strips_unrequested_words(fresh, monkeypatch):
    import asyncio
    from app.local_stages import LocalStageExecutor
    from app.pipeline_run import PipelineRequest, run_pipeline

    p = fresh()
    seen = []

    def fake_transcribe(audio, **kwargs):
        seen.append(kwargs)
        return provider_result()

    def fake_align(audio, res):
        res.alignment_status = {"status": "ok", "source": "provider"}
        return res

    def fake_diarize(audio, res, **kw):
        return res

    monkeypatch.setattr(p, "transcribe", fake_transcribe)
    monkeypatch.setattr(p, "align", fake_align)
    monkeypatch.setattr(p, "diarize", fake_diarize)

    kept = asyncio.run(run_pipeline(
        AUDIO,
        PipelineRequest(word_timestamps=True, should_diarize=False),
        LocalStageExecutor(),
    ))
    assert seen[-1]["need_word_timestamps"] is True
    assert kept.payload["segments"][0]["words"] and kept.payload["word_segments"]
    assert kept.alignment_status == {"status": "ok", "source": "provider"}
    assert not any(key.startswith("_") for key in kept.payload)

    stripped = asyncio.run(run_pipeline(
        AUDIO,
        PipelineRequest(word_timestamps=False, should_diarize=True),
        LocalStageExecutor(),
    ))
    # Diarization alone is enough to ask the provider for word times...
    assert seen[-1]["need_word_timestamps"] is True
    # ...but unrequested words never reach the response.
    assert "words" not in stripped.payload["segments"][0]
    assert "word_segments" not in stripped.payload
    assert not any(key.startswith("_") for key in stripped.payload)
    assert stripped.alignment_status == {"status": "ok", "source": "provider"}
