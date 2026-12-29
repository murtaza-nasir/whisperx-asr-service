"""task=diarize: the speaker turns without a transcription."""

import types

import pytest
from fastapi import HTTPException

from app import jobs as jobs_mod
from app import response_format
from app.pipeline_run import Result
from test_diarize_direct import AUDIO, Model
from test_model_selection import fresh  # noqa: F401  (fixture)


def speakers(p, monkeypatch, model, **kwargs):
    def not_run(*_args, **_kwargs):
        raise AssertionError("no transcription or alignment is run")

    monkeypatch.setattr(p, "transcribe", not_run)
    monkeypatch.setattr(p, "align", not_run)
    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: types.SimpleNamespace(model=model))
    monkeypatch.setattr(p.torch, "from_numpy", lambda array: array, raising=False)
    return p.diarize(AUDIO, Result(payload={"task": "diarize"}), **kwargs)


@pytest.mark.parametrize("resegment", ["false", "true"])
def test_the_turns_are_returned_with_and_without_overlaps(fresh, monkeypatch, resegment):
    p, model = fresh(HF_TOKEN="hf_test", RESEGMENT_BY_SPEAKER=resegment), Model()
    result = speakers(p, monkeypatch, model, min_speakers=2, max_speakers=4,
                      return_speaker_embeddings=True)
    assert result.payload == {
        "task": "diarize",
        "duration": 1.0,
        "turns": [{"start": 0.0, "end": 6.0, "speaker": "SPEAKER_00"},
                  {"start": 4.0, "end": 10.0, "speaker": "SPEAKER_01"}],
        "exclusive_turns": [{"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"},
                            {"start": 5.0, "end": 10.0, "speaker": "SPEAKER_01"}],
    }
    assert result.diarization_status == {"status": "ok"}
    assert result.speaker_embeddings == {"SPEAKER_00": [1.0], "SPEAKER_01": [2.0]}
    assert model.calls == [{"min_speakers": 2, "max_speakers": 4}]


def test_out_of_memory_is_retried(fresh, monkeypatch):
    p, model = fresh(HF_TOKEN="hf_test"), Model([RuntimeError("CUDA out of memory")])
    result = speakers(p, monkeypatch, model)
    assert len(result.payload["turns"]) == 2 and len(model.calls) == 2


def test_a_failure_is_an_error_without_a_transcript_to_return(fresh, monkeypatch):
    p = fresh(HF_TOKEN="hf_test", DIARIZE_ON_ERROR="flag")
    with pytest.raises(p.DiarizationError):
        speakers(p, monkeypatch, Model([ValueError("broken")]))


def test_the_task_is_refused_without_a_token(fresh):
    p = fresh(HF_TOKEN="")
    assert p.diarization_available() is False
    with pytest.raises(p.InvalidTaskError, match="HF_TOKEN"):
        p.validate_task("diarize")
    assert p.validate_task("transcribe") == "transcribe"


def test_the_token_is_not_required_for_nemotron(fresh):
    p = fresh(HF_TOKEN="", DIARIZE_BACKEND="nemotron")
    assert p.diarization_available() is True
    assert p.validate_task("diarize") == "diarize"


def test_the_language_is_not_checked(fresh):
    p = fresh(HF_TOKEN="hf_test")
    assert p.validate_language("not-a-language", "diarize") is None


def test_transcription_parameters_make_no_difference_for_a_job():
    base = {"task": "diarize", "num_speakers": 2}
    other = {**base, "model": "tiny", "language": "de", "hotwords": "x"}
    assert jobs_mod.used_params(base) == jobs_mod.used_params(other)
    assert jobs_mod.used_params({**base, "num_speakers": 3}) != jobs_mod.used_params(base)
    transcription = {"task": "transcribe", "model": "tiny"}
    assert jobs_mod.used_params(transcription) is transcription


def job(tmp_path, params, elapsed, finished=False):
    j = jobs_mod.Job("a" * 32, str(tmp_path), params=params, dedupe_key="k")
    j.audio_seconds, j.started_at = 1000.0, 5000.0
    j.stage, j.stage_started_at, j.status = "diarize", 5000.0, jobs_mod.RUNNING
    if finished:
        j.finished_at = 5000.0 + elapsed
    return j


def test_the_progress_starts_at_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_mod.time, "time", lambda: 5005.0)
    j = job(tmp_path, {"task": "diarize"}, 5)
    assert j.progress(100.0)["fraction"] == 0.5
    j.params = {"task": "transcribe"}
    assert j.progress(100.0)["fraction"] >= 0.85


def test_the_throughput_is_measured_for_each_task(tmp_path):
    store = jobs_mod.JobStore(str(tmp_path))
    speakers_job = job(tmp_path, {"task": "diarize"}, 5, finished=True)
    transcription = job(tmp_path, {"task": "transcribe"}, 5, finished=True)
    store.observe(speakers_job)
    assert store.rate_for(speakers_job) > jobs_mod.INITIAL_DIARIZE_REALTIME_FACTOR
    assert store.rate_for(transcription) == jobs_mod.INITIAL_REALTIME_FACTOR


@pytest.mark.parametrize("output_format", ["text", "srt", "vtt", "tsv"])
def test_only_json_is_available(output_format):
    with pytest.raises(HTTPException) as refused:
        response_format.check_output_format(output_format, "diarize")
    assert refused.value.status_code == 400
    response_format.check_output_format(output_format, "transcribe")
