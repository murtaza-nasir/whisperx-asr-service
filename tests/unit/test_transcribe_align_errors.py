"""Transcription and alignment when something fails: smaller batches, the
alignment status, and the language of the file."""

import types

import numpy as np
import pytest

from app import cancellation
from test_model_selection import fresh  # noqa: F401  (fixture)

AUDIO = np.zeros(16000, np.float32)
OOM = RuntimeError("CUDA failed with error out of memory")
AFTER_OOM = RuntimeError("parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal")


def result(language="de"):
    return {"language": language, "segments": [{"text": "hallo", "start": 0.0, "end": 1.0}]}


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
    assert aligned["language"] == "de"
    assert aligned["_alignment"] == {"status": "ok"}


def test_a_failed_alignment_is_reported(fresh, monkeypatch):
    p = fresh()
    aligner(p, monkeypatch, ValueError("broken"))
    aligned = p.align(AUDIO, result())
    assert aligned["_alignment"] == {"status": "failed", "error": "broken"}
    assert aligned["segments"][0]["text"] == "hallo"


def test_a_language_without_a_model_is_unavailable(fresh, monkeypatch):
    p = fresh()
    aligner(p, monkeypatch, ValueError("No default align-model for language: xx"))
    assert p.align(AUDIO, result("xx"))["_alignment"]["status"] == "unavailable"


def test_alignment_is_retried_once_after_out_of_memory(fresh, monkeypatch):
    p = fresh()
    aligner(p, monkeypatch, OOM)
    assert p.align(AUDIO, result())["_alignment"] == {"status": "ok"}
    aligner(p, monkeypatch, OOM, OOM)
    assert p.align(AUDIO, result())["_alignment"]["status"] == "failed"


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
        return result()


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
    fresh()
    from app.request_flow import alignment_field
    from app.response_format import format_asr_response
    failed = dict(result(), _alignment={"status": "failed", "error": "x"})
    body = json.loads(format_asr_response(failed, "de", "json", alignment=alignment_field(failed)).body)
    assert body["alignment"] == {"status": "failed", "error": "x"}
    assert "_alignment" not in failed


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
