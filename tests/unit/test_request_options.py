"""Prompt, hotwords, language and task stay with their own request.

The loaded Whisper pipeline is shared by the requests that run at the same
time (GPU_CONCURRENCY above 1), and a run sets these values on the pipeline.
"""
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from app import pipeline
from app.pipeline import request_pipeline


@dataclass
class _Options:
    initial_prompt: Optional[str] = None
    hotwords: Optional[str] = None
    beam_size: int = 5


class _Pipeline:
    def __init__(self):
        self.options = _Options()
        self.model = object()
        self.tokenizer = None

    def transcribe(self, audio, **kwargs):
        seen = []
        for _ in range(5):
            seen.append((self.options.initial_prompt, self.options.hotwords))
            time.sleep(0.01)
        self.tokenizer = audio
        return seen


def test_requests_keep_their_own_prompt_and_hotwords():
    shared = _Pipeline()
    results = {}

    def run(name, prompt, hotwords):
        results[name] = request_pipeline(shared, prompt, hotwords).transcribe(name)

    threads = [threading.Thread(target=run, args=("a", "Names: Akme", "Akme")),
               threading.Thread(target=run, args=("b", None, None)),
               threading.Thread(target=run, args=("c", "Other prompt", None))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert set(results["a"]) == {("Names: Akme", "Akme")}
    assert set(results["b"]) == {(None, None)}
    assert set(results["c"]) == {("Other prompt", None)}


def test_the_shared_pipeline_is_not_changed():
    shared = _Pipeline()
    copy = request_pipeline(shared, "prompt", "words")
    copy.transcribe("audio")
    assert shared.options == _Options()
    assert shared.tokenizer is None
    assert copy.model is shared.model
    assert copy.options.beam_size == 5


class _WhisperXPipeline(_Pipeline):
    """Sets the tokenizer for the language and resets it, as in WhisperX."""
    preset_language = None

    def __init__(self, parties):
        super().__init__()
        self.together = threading.Barrier(parties, timeout=10)

    def transcribe(self, audio, batch_size=None, language=None, task=None):
        if self.tokenizer is None:
            self.tokenizer = (language, task)
        self.together.wait()
        used = self.tokenizer
        options = (self.options.initial_prompt, self.options.hotwords)
        self.together.wait()
        self.tokenizer = None
        return {"segments": [{"text": repr((used, options)), "start": 0.0, "end": 1.0}],
                "language": language}


def test_overlapping_transcriptions_keep_their_language_and_options(monkeypatch):
    requests = [dict(language="de", task="transcribe", initial_prompt="Namen: Akme", hotwords=None),
                dict(language="en", task="transcribe", initial_prompt=None, hotwords="Acme"),
                dict(language="fr", task="translate", initial_prompt=None, hotwords=None)]
    shared = _WhisperXPipeline(len(requests))
    monkeypatch.setattr(pipeline, "ASR_BACKEND", "whisper")
    monkeypatch.setattr(pipeline, "load_whisper_model", lambda *a, **k: shared)
    texts = [None] * len(requests)

    def run(i):
        result = pipeline.transcribe(np.zeros(16000, dtype=np.float32), model_name="tiny", **requests[i])
        texts[i] = result.payload["segments"][0]["text"]

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(requests))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert texts == [repr(((r["language"], r["task"]), (r["initial_prompt"], r["hotwords"])))
                     for r in requests]


def test_the_silero_model_is_used_by_one_request_at_a_time():
    running, most = [], []

    class Silero:
        def get_speech_timestamps(self, audio, threshold):
            running.append(audio)
            most.append(len(running))
            time.sleep(0.02)
            running.remove(audio)
            return [audio, threshold]

    shared = _Pipeline()
    shared.vad_model = Silero()
    pipeline._use_silero_one_at_a_time(shared)
    results = {}

    def run(i):
        vad = request_pipeline(shared, None, None).vad_model
        results[i] = vad.get_speech_timestamps(i, threshold=0.5)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max(most) == 1
    assert results == {i: [i, 0.5] for i in range(4)}
