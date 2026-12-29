"""A failed diarization is reported, not dropped silently; an out-of-memory
error is retried once."""

import numpy as np
import pytest

from app.pipeline_run import Result
from test_model_selection import fresh  # noqa: F401  (fixture)

AUDIO = np.zeros(16000, np.float32)


def _result():
    return Result(payload={
        "language": "en",
        "segments": [{"text": "hi", "start": 0.0, "end": 1.0}],
    })


class _Turns(list):
    pass


def _pipeline_with(monkeypatch, p, behaviours):
    calls = []

    def model(audio, **kwargs):
        calls.append(kwargs)
        action = behaviours[min(len(calls), len(behaviours)) - 1]
        if isinstance(action, BaseException):
            raise action
        return _Turns([{"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"}])

    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: model)
    return calls


def test_success_is_marked_ok(fresh, monkeypatch):
    p = fresh(HF_TOKEN="hf_test")
    _pipeline_with(monkeypatch, p, [None])
    result = p.diarize(AUDIO, _result())
    assert result.diarization_status == {"status": "ok"}
    assert result.payload["segments"][0]["speaker"] == "SPEAKER_00"
    assert "_diarization" not in result.payload


def test_a_failure_is_flagged_by_default(fresh, monkeypatch):
    p = fresh(HF_TOKEN="hf_test")
    calls = _pipeline_with(monkeypatch, p, [ValueError("bad input")])
    result = p.diarize(AUDIO, _result())
    assert len(calls) == 1                       # not an OOM: no retry
    assert result.diarization_status == {"status": "failed", "error": "bad input"}
    assert result.speaker_embeddings is None
    assert "speaker" not in result.payload["segments"][0]


def test_out_of_memory_is_retried_once(fresh, monkeypatch):
    p = fresh(HF_TOKEN="hf_test")
    calls = _pipeline_with(monkeypatch, p, [RuntimeError("CUDA out of memory. Tried to allocate"), None])
    result = p.diarize(AUDIO, _result())
    assert len(calls) == 2
    assert result.diarization_status["status"] == "ok"


def test_fail_mode_raises(fresh, monkeypatch):
    p = fresh(HF_TOKEN="hf_test", DIARIZE_ON_ERROR="fail")
    _pipeline_with(monkeypatch, p, [RuntimeError("CUDA out of memory")] * 2)
    with pytest.raises(p.DiarizationError):
        p.diarize(AUDIO, _result())


def test_without_a_token_diarization_is_unavailable(fresh, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    p = fresh()
    result = p.diarize(AUDIO, _result())
    assert result.diarization_status["status"] == "unavailable"
    assert result.speaker_embeddings is None
