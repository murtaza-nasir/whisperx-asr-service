"""Choosing the diarization backend from the environment.

DIARIZE_BACKEND selects pyannote (default) or nemotron at startup. Nemotron
runs NVIDIA Nemotron-3-Diarization through Transformers, needs no HF_TOKEN,
and has no speaker embeddings or speaker-count parameters.
"""

import contextlib
import copy
import logging
import sys
import types

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.pipeline_run import Result
from test_model_selection import fresh  # noqa: F401  (fixture)

AUDIO = np.zeros(16000, np.float32)
RESULT = {"language": "en", "segments": [
    {"text": "hi there", "start": 0.2, "end": 1.0,
     "words": [{"word": "hi", "start": 0.2, "end": 0.5}]},
    {"text": "later", "start": 5.2, "end": 6.0},
]}


def make_result():
    return Result(payload=copy.deepcopy(RESULT))


class FakeNemotron:
    def __init__(self, failures=()):
        self.failures = list(failures)
        self.calls = []

    def diarize(self, audio):
        self.calls.append(audio)
        if self.failures:
            raise self.failures.pop(0)
        from app.speakers import SpeakerTurns
        return SpeakerTurns([(0.0, 5.0, "SPEAKER_00"), (5.0, 10.0, "SPEAKER_01")])


def _fresh(fresh, monkeypatch, **env):
    if "HF_TOKEN" not in env:
        monkeypatch.delenv("HF_TOKEN", raising=False)
    return fresh(**env)


# ------------------------------------------------------------ selection

@pytest.mark.parametrize("value", [None, "", "   "])
def test_unset_or_empty_backend_is_pyannote(fresh, monkeypatch, value):
    env = {} if value is None else {"DIARIZE_BACKEND": value}
    p = _fresh(fresh, monkeypatch, **env)
    assert p.DIARIZE_BACKEND == "pyannote"


@pytest.mark.parametrize("value,expected", [
    ("pyannote", "pyannote"), (" PyAnnOtE ", "pyannote"),
    ("nemotron", "nemotron"), (" NEMOTRON ", "nemotron"),
])
def test_backend_names_are_normalised(fresh, monkeypatch, value, expected):
    p = _fresh(fresh, monkeypatch, DIARIZE_BACKEND=value)
    assert p.DIARIZE_BACKEND == expected


def test_an_unknown_backend_is_replaced_by_pyannote_with_a_warning(fresh, monkeypatch, caplog):
    p = _fresh(fresh, monkeypatch, DIARIZE_BACKEND="sortformer")
    assert p.DIARIZE_BACKEND == "pyannote"
    assert "DIARIZE_BACKEND='sortformer'" in caplog.text


def test_startup_log_names_the_backend_and_its_capabilities(fresh, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="app.pipeline")
    _fresh(fresh, monkeypatch, DIARIZE_BACKEND="nemotron")
    assert "Diarization backend: nemotron" in caplog.text
    assert "no speaker embeddings" in caplog.text
    caplog.clear()
    _fresh(fresh, monkeypatch)
    assert "Diarization backend: pyannote" in caplog.text
    assert "speaker embeddings available" in caplog.text


# ------------------------------------------------------------ token and preload

def test_pyannote_without_token_is_unavailable_without_loading(fresh, monkeypatch):
    p = _fresh(fresh, monkeypatch)
    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: pytest.fail("loaded"))
    result = p.diarize(AUDIO, make_result())
    assert result.diarization_status == {"status": "unavailable", "error": "HF_TOKEN is not set"}
    assert result.speaker_embeddings is None


def test_nemotron_without_token_runs_diarization(fresh, monkeypatch):
    p = _fresh(fresh, monkeypatch, DIARIZE_BACKEND="nemotron")
    fake = FakeNemotron()
    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: fake)
    result = p.diarize(AUDIO, make_result())
    assert result.diarization_status == {"status": "ok"}
    assert result.speaker_embeddings is None
    assert result.payload["segments"][0]["speaker"] == "SPEAKER_00"
    assert result.payload["segments"][0]["words"][0]["speaker"] == "SPEAKER_00"
    assert result.payload["segments"][1]["speaker"] == "SPEAKER_01"
    assert len(fake.calls) == 1


def test_preload_pyannote_without_token_does_nothing(fresh, monkeypatch):
    p = _fresh(fresh, monkeypatch)
    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: pytest.fail("loaded"))
    assert p.preload_diarization_pipeline("test") is False


def test_preload_pyannote_with_token_loads(fresh, monkeypatch):
    p = _fresh(fresh, monkeypatch, HF_TOKEN="hf_test")
    calls = []
    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: calls.append(1) or object())
    assert p.preload_diarization_pipeline("test") is True
    assert calls == [1]


def test_preload_nemotron_needs_no_token(fresh, monkeypatch):
    p = _fresh(fresh, monkeypatch, DIARIZE_BACKEND="nemotron")
    calls = []
    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: calls.append(1) or object())
    assert p.preload_diarization_pipeline("test") is True
    assert calls == [1]


def test_preload_logs_the_backend_for_ray_workers(fresh, monkeypatch, caplog):
    p = _fresh(fresh, monkeypatch, DIARIZE_BACKEND="nemotron")
    caplog.set_level(logging.INFO, logger="app.pipeline")
    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: object())
    assert p.preload_diarization_pipeline("DiarizeDeployment") is True
    assert "Diarization backend: nemotron" in caplog.text
    assert "DiarizeDeployment: preloading diarization pipeline" in caplog.text


# ------------------------------------------------------------ hints and embeddings

def test_count_hints_warn_once_then_are_ignored(fresh, monkeypatch, caplog):
    p = _fresh(fresh, monkeypatch, DIARIZE_BACKEND="nemotron")
    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: FakeNemotron())
    caplog.set_level(logging.DEBUG, logger="app.pipeline")
    p.diarize(AUDIO, make_result(), num_speakers=2, min_speakers=1, max_speakers=3)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "Speaker-count parameters are not used" in r.getMessage()]
    assert len(warnings) == 1 and "num_speakers=2" in warnings[0].getMessage()
    caplog.clear()
    result = p.diarize(AUDIO, make_result(), min_speakers=2, max_speakers=4)
    assert result.diarization_status == {"status": "ok"}
    assert not [r for r in caplog.records if r.levelno == logging.WARNING and "Speaker-count parameters" in r.getMessage()]
    assert [r for r in caplog.records if r.levelno == logging.DEBUG and "Speaker-count parameters are not used" in r.getMessage()]


def test_embeddings_request_is_omitted_and_logged_once(fresh, monkeypatch, caplog):
    p = _fresh(fresh, monkeypatch, DIARIZE_BACKEND="nemotron")
    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: FakeNemotron())
    caplog.set_level(logging.DEBUG, logger="app.pipeline")
    result = p.diarize(AUDIO, make_result(), return_speaker_embeddings=True)
    assert result.diarization_status == {"status": "ok"}
    assert result.speaker_embeddings is None
    infos = [r for r in caplog.records if r.levelno == logging.INFO and "not available with DIARIZE_BACKEND=nemotron" in r.getMessage()]
    assert len(infos) == 1
    caplog.clear()
    p.diarize(AUDIO, make_result(), return_speaker_embeddings=True)
    assert not [r for r in caplog.records if r.levelno == logging.INFO and "DIARIZE_BACKEND=nemotron" in r.getMessage()]
    assert [r for r in caplog.records if r.levelno == logging.DEBUG and "DIARIZE_BACKEND=nemotron" in r.getMessage()]


# ------------------------------------------------------------ failures

def test_nemotron_failure_is_flagged_by_default(fresh, monkeypatch):
    p = _fresh(fresh, monkeypatch, DIARIZE_BACKEND="nemotron")
    fake = FakeNemotron([ValueError("bad audio")])
    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: fake)
    result = p.diarize(AUDIO, make_result())
    assert len(fake.calls) == 1
    assert result.diarization_status == {"status": "failed", "error": "bad audio"}
    assert result.speaker_embeddings is None


def test_nemotron_failure_raises_in_fail_mode(fresh, monkeypatch):
    p = _fresh(fresh, monkeypatch, DIARIZE_BACKEND="nemotron", DIARIZE_ON_ERROR="fail")
    fake = FakeNemotron([ValueError("bad audio")])
    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: fake)
    with pytest.raises(p.DiarizationError):
        p.diarize(AUDIO, make_result())


def test_nemotron_does_not_retry_out_of_memory(fresh, monkeypatch):
    p = _fresh(fresh, monkeypatch, DIARIZE_BACKEND="nemotron")
    fake = FakeNemotron([RuntimeError("CUDA out of memory. Tried to allocate")])
    monkeypatch.setattr(p, "load_diarize_pipeline", lambda: fake)
    result = p.diarize(AUDIO, make_result())
    assert len(fake.calls) == 1
    assert result.diarization_status["status"] == "failed"


# ------------------------------------------------------------ Nemotron adapter and loader

class _Inputs(dict):
    def __init__(self):
        super().__init__(input_features=[[1.0]], attention_mask="MASK")
        self.moved_to = None

    def to(self, *args, **kwargs):
        self.moved_to = (args, kwargs)
        return self

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class _Processor:
    def __init__(self):
        self.call_kwargs = None
        self.extract_args = None

    def __call__(self, audio, **kwargs):
        self.call_kwargs = kwargs
        return _Inputs()

    def extract_speaker_dict(self, logits, attention_mask=None, threshold=0.5):
        self.extract_args = (logits, attention_mask)
        return [[
            {"Start": 0.0, "End": 1.25, "Speaker": 0},
            {"Start": 1.0, "End": 2.5, "Speaker": 1},
            {"Start": 2.5, "End": 4.0, "Speaker": "guest"},
        ]]


class _Model:
    device = "cuda:0"
    dtype = "float16"

    def __init__(self):
        self.received = None

    def __call__(self, **inputs):
        self.received = inputs
        return types.SimpleNamespace(logits="LOGITS")


def test_nemotron_adapter_matches_transformers_offline_api(fresh, monkeypatch):
    p = _fresh(fresh, monkeypatch, DIARIZE_BACKEND="nemotron")
    processor, model = _Processor(), _Model()
    calls = []

    @contextlib.contextmanager
    def inference_mode():
        calls.append("inference_mode")
        yield

    monkeypatch.setattr(p.torch, "inference_mode", inference_mode)
    monkeypatch.setattr(p.cancellation, "check", lambda: calls.append("cancel-check"))
    turns = p._NemotronDiarizer(processor, model).diarize(AUDIO)
    assert processor.call_kwargs == {"sampling_rate": 16000}
    assert p.torch.backends.cuda.matmul.allow_tf32 is False
    assert p.torch.backends.cudnn.allow_tf32 is False
    assert processor.extract_args == ("LOGITS", "MASK")
    assert model.received["attention_mask"] == "MASK"
    assert calls[0] == "inference_mode" and "cancel-check" in calls
    assert list(turns.starts) == [0.0, 1.0, 2.5]
    assert list(turns.ends) == [1.25, 2.5, 4.0]
    assert turns.speakers == ["SPEAKER_00", "SPEAKER_01", "guest"]


def test_nemotron_loader_uses_transformers_without_device_map_or_token(fresh, monkeypatch):
    p = _fresh(fresh, monkeypatch, DIARIZE_BACKEND="nemotron")
    processor_calls, model_calls, to_calls, eval_calls = [], [], [], []

    class FakeModel:
        device = "cpu"
        dtype = "float32"

        def to(self, device):
            to_calls.append(device)
            return self

        def eval(self):
            eval_calls.append(1)
            return self

    class AutoProcessor:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            processor_calls.append((model_id, kwargs))
            return _Processor()

    class AutoModelForAudioFrameClassification:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            model_calls.append((model_id, kwargs))
            return FakeModel()

    fake = types.ModuleType("transformers")
    fake.AutoProcessor = AutoProcessor
    fake.AutoModelForAudioFrameClassification = AutoModelForAudioFrameClassification
    monkeypatch.setitem(sys.modules, "transformers", fake)

    first = p.load_diarize_pipeline()
    second = p.load_diarize_pipeline()
    assert first is second and isinstance(first, p._NemotronDiarizer)
    assert processor_calls == [("nvidia/Nemotron-3-Diarization", {})]
    assert model_calls == [("nvidia/Nemotron-3-Diarization", {})]
    assert "device_map" not in model_calls[0][1]
    assert to_calls == [p.DEVICE]
    assert eval_calls == [1]


# ------------------------------------------------------------ health

@pytest.mark.parametrize("env,expected", [
    ({}, "pyannote"), ({"DIARIZE_BACKEND": "nemotron"}, "nemotron"),
])
def test_health_reports_the_diarization_backend(fresh, monkeypatch, env, expected):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    main = fresh(module="app.main", PRELOAD_MODEL="", **env)
    client = TestClient(main.app)
    r = client.get("/health")
    assert r.status_code == 200, r.text
    assert r.json()["diarization_backend"] == expected


def test_ray_health_reports_the_diarization_backend():
    import os
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with open(os.path.join(root, "app", "serve_app.py"), encoding="utf-8") as handle:
        source = handle.read()
    assert '"diarization_backend": DIARIZE_BACKEND' in source


def test_ray_ingress_logs_the_backend_after_logging_is_configured():
    import os
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with open(os.path.join(root, "app", "serve_app.py"), encoding="utf-8") as handle:
        source = handle.read()
    call = "logger.info(describe_diarization_backend())"
    assert call in source
    assert source.index("logging.basicConfig(") < source.index(call)
