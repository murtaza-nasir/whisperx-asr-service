"""Stand-in for the part of transformers used by Nemotron-3-Diarization.

No download, no torch tensors: the processor records the audio duration and
extract_speaker_dict() returns deterministic turns, alternating speakers every
5 seconds (speaker 0 first, as the real model numbers them by first arrival).
"""

from types import SimpleNamespace

SAMPLE_RATE = 16000
TURN_SECONDS = 5.0
LOADED_PROCESSORS = []
LOADED_MODELS = []


class _BatchFeature(dict):
    def __init__(self, duration):
        super().__init__(
            input_features=[[0.0]],
            attention_mask="stub-attention-mask",
            _duration=duration,
        )
        self.duration = duration
        self.moved_to = None

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def to(self, *args, **kwargs):
        self.moved_to = (args, kwargs)
        return self


class _Logits:
    def __init__(self, duration):
        self.duration = duration


class _Processor:
    def __init__(self, model_id):
        self.model_id = model_id

    def __call__(self, audio, sampling_rate=None, **kwargs):
        if isinstance(audio, (list, tuple)):
            audio = audio[0]
        rate = sampling_rate or SAMPLE_RATE
        return _BatchFeature(len(audio) / rate)

    def extract_speaker_dict(self, logits, attention_mask=None, threshold=0.5):
        duration = getattr(logits, "duration", 0.0)
        if duration <= 0:
            return [[]]
        segments = []
        start = 0.0
        slot = 0
        while start < duration:
            end = min(duration, start + TURN_SECONDS)
            segments.append({
                "Start": round(start, 2),
                "End": round(end, 2),
                "Speaker": slot % 2,
            })
            start = end
            slot += 1
        return [segments]


class _Model:
    def __init__(self, model_id):
        self.model_id = model_id
        self.device = "cpu"
        self.dtype = "float32"
        self.eval_called = False
        self.moved_to = None

    def to(self, *args, **kwargs):
        self.moved_to = (args, kwargs)
        return self

    def eval(self):
        self.eval_called = True
        return self

    def __call__(self, **inputs):
        return SimpleNamespace(logits=_Logits(inputs["_duration"]))


def _processor_from_pretrained(model_id, **kwargs):
    LOADED_PROCESSORS.append(model_id)
    return _Processor(model_id)


def _model_from_pretrained(model_id, **kwargs):
    LOADED_MODELS.append(model_id)
    return _Model(model_id)


class AutoProcessor:
    @staticmethod
    def from_pretrained(model_id, **kwargs):
        return _processor_from_pretrained(model_id, **kwargs)


class AutoModelForAudioFrameClassification:
    @staticmethod
    def from_pretrained(model_id, **kwargs):
        return _model_from_pretrained(model_id, **kwargs)
