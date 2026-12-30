"""The pyannote pipeline is called directly: exclusive turns, smaller batches
after an out-of-memory error, and a cancel that stops it."""

import random
import types

import numpy as np
import pytest

from app import cancellation
from app.pipeline_run import Result
from app.speakers import SpeakerTurns, assign_speakers
from test_model_selection import fresh  # noqa: F401  (fixture)

AUDIO = np.zeros(16000, np.float32)


class Turns:
    def __init__(self, *turns):
        self.turns = turns

    def itertracks(self, yield_label=True):
        for start, end, speaker in self.turns:
            yield types.SimpleNamespace(start=start, end=end), "_", speaker

    def labels(self):
        return sorted({t[2] for t in self.turns})


class Model:
    segmentation_batch_size = 32
    embedding_batch_size = 32

    def __init__(self, failures=()):
        self.failures = list(failures)
        self.sizes = []
        self.calls = []

    def __call__(self, file, hook=None, **counts):
        self.calls.append(counts)
        self.sizes.append((self.segmentation_batch_size, self.embedding_batch_size))
        hook("segmentation", None, file=file, total=2, completed=1)
        if self.failures:
            raise self.failures.pop(0)
        return types.SimpleNamespace(
            speaker_diarization=Turns((0, 6, "SPEAKER_00"), (4, 10, "SPEAKER_01")),
            exclusive_speaker_diarization=Turns((0, 5, "SPEAKER_00"), (5, 10, "SPEAKER_01")),
            speaker_embeddings=np.array([[1.0], [2.0]]))


def run(p, monkeypatch, model, **kwargs):
    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: types.SimpleNamespace(model=model))
    monkeypatch.setattr(p.torch, "from_numpy", lambda array: array, raising=False)  # not in the CI stub
    words = [{"word": "a", "start": 4.1, "end": 4.9}, {"word": "b", "start": 5.1, "end": 5.9}, {"word": "c"}]
    return p.diarize(AUDIO, Result(payload={"language": "en", "segments": [
        {"text": "a b c", "start": 0.0, "end": 9.0, "words": words}]}), **kwargs)


def test_a_word_in_an_overlap_gets_the_speaker_of_the_exclusive_turn(fresh, monkeypatch):
    p, model = fresh(HF_TOKEN="hf_test"), Model()
    result = run(p, monkeypatch, model, num_speakers=2, return_speaker_embeddings=True)
    words = result.payload["segments"][0]["words"]
    assert [w.get("speaker") for w in words] == ["SPEAKER_00", "SPEAKER_01", None]
    assert result.speaker_embeddings == {"SPEAKER_00": [1.0], "SPEAKER_01": [2.0]}
    assert result.diarization_status == {"status": "ok"}
    assert model.calls == [{"num_speakers": 2}]


@pytest.mark.parametrize("error", [
    MemoryError("batch_size ( 32) is probably too large. Try with a smaller value"),
    RuntimeError("CUDA out of memory. Tried to allocate"),
])
def test_out_of_memory_is_retried_with_smaller_batches(fresh, monkeypatch, error):
    p, model = fresh(HF_TOKEN="hf_test"), Model([error, error])
    result = run(p, monkeypatch, model)
    assert result.diarization_status == {"status": "ok"}
    assert model.sizes == [(32, 32), (8, 8), (2, 2)]
    assert (model.segmentation_batch_size, model.embedding_batch_size) == (32, 32)


def test_a_cancel_ends_the_diarization(fresh, monkeypatch, tmp_path):
    p, model = fresh(HF_TOKEN="hf_test"), Model()
    audio = str(tmp_path / "audio.f32")
    with cancellation.watching(audio):
        run(p, monkeypatch, model)
        cancellation.request(audio)
        with pytest.raises(cancellation.JobCancelled):
            run(p, monkeypatch, model)
    assert len(model.calls) == 1
    run(p, monkeypatch, model)   # another job on the same thread


def test_speakers_match_a_search_through_every_turn():
    rng = np.random.RandomState(3)
    edges = np.cumsum(rng.uniform(0.1, 3.0, 400))
    turns = [(edges[i], edges[i + 1], f"S{rng.randint(4)}") for i in range(0, 398, 2)]
    fast = SpeakerTurns(reversed(turns))
    for start in rng.uniform(0, edges[-1], 500):
        end = start + rng.uniform(0.05, 9.0)
        totals = {}
        for s, e, who in turns:
            if min(e, end) > max(s, start):
                totals[who] = totals.get(who, 0) + min(e, end) - max(s, start)
        found = fast.speaker_of(start, end)
        assert found == (max(totals, key=totals.get) if totals else None)
        if not totals:
            nearest = min(turns, key=lambda t: max(t[0] - end, start - t[1]))
            assert fast.speaker_of(start, end, nearest=True) == nearest[2]


def test_a_transcript_without_turns_stays_without_speakers():
    result = assign_speakers(SpeakerTurns([]), {"segments": [{"start": 0, "end": 1}]}, True)
    assert result == {"segments": [{"start": 0, "end": 1}]}


def test_overlapping_turns_match_a_scan_of_every_turn():
    """Pauses filled by pyannote make the exclusive turns overlap."""
    turns = SpeakerTurns([(0, 10, "A"), (1, 1.2, "B")])
    assert [turns.speaker_of(3, 3.5), turns.speaker_of(5, 5.5, True), turns.speaker_of(11, 12, True)] == ["A"] * 3
    rng = random.Random(3)
    for _ in range(200):
        spans = [(s, s + rng.uniform(0.1, 9), rng.choice("ABC")) for s in (rng.uniform(0, 60) for _ in range(12))]
        turns = SpeakerTurns(spans)
        for _ in range(20):
            start = rng.uniform(0, 70)
            end = start + rng.uniform(0.05, 2)
            totals = {}
            for s, e, who in spans:
                if min(e, end) > max(s, start):
                    totals[who] = totals.get(who, 0) + min(e, end) - max(s, start)
            nearest = min(max(s - end, start - e) for s, e, _ in spans)
            found = turns.speaker_of(start, end)
            if totals:
                assert totals[found] == pytest.approx(max(totals.values()))
            else:
                assert found is None
                who = turns.speaker_of(start, end, True)
                assert min(max(s - end, start - e) for s, e, w in spans if w == who) == pytest.approx(nearest)


def _run_flagged(p, monkeypatch, model, flags):
    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: types.SimpleNamespace(model=model))
    monkeypatch.setattr(p.torch, "from_numpy", lambda array: array, raising=False)
    words = [{"word": "a", "start": 4.1, "end": 4.9}, {"word": "b", "start": 5.1, "end": 5.9}, {"word": "c"}]
    segment = {"text": "a b c", "start": 0.0, "end": 9.0, "words": words}
    # The resegmentation flags live on the Result, not on segments.
    return p.diarize(AUDIO, Result(payload={"language": "en", "segments": [segment]}, **flags))


def test_segments_built_from_provider_words_are_resegmented(fresh, monkeypatch):
    p = fresh(HF_TOKEN="hf_test")
    result = _run_flagged(p, monkeypatch, Model(), {"_segments_from_provider_words": True})
    # The single segment spans the 5s speaker change, so rebuilding at
    # speaker turns splits it into one segment per speaker.
    assert [s.get("speaker") for s in result.payload["segments"]] == ["SPEAKER_00", "SPEAKER_01"]


def test_provider_returned_segments_are_not_resegmented_by_default(fresh, monkeypatch):
    p = fresh(HF_TOKEN="hf_test")
    result = _run_flagged(p, monkeypatch, Model(), {"_provider_words": True})
    # Provider segments are preserved; only the segment speaker is set.
    assert len(result.payload["segments"]) == 1
    assert result.payload["segments"][0]["text"] == "a b c"
