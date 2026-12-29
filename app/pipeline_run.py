"""
Pipeline planning and the Result contract.

This module owns the decision of which Pipeline stages run and carries the
Result between them. It has no ML or Ray imports: callers supply a stage
executor and an optional stage callback.
"""

import math
import numbers
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Protocol

DIARIZE_TASK = "diarize"

_HIDDEN_BACKEND_KEYS = (
    "_asr_backend",
    "_language_name",
    "_qwen_align",
    "_provider_words",
    "_segments_from_provider_words",
)
_HIDDEN_STATUS_KEYS = ("_diarization", "_alignment")


def _absorb_hidden_payload(result: Any) -> None:
    payload = result.payload
    if result.diarization_status is None and payload.get("_diarization") is not None:
        result.diarization_status = payload["_diarization"]
    if result.alignment_status is None and payload.get("_alignment") is not None:
        result.alignment_status = payload["_alignment"]
    if result._asr_backend is None and payload.get("_asr_backend") is not None:
        result._asr_backend = payload["_asr_backend"]
    if result._language_name is None and payload.get("_language_name") is not None:
        result._language_name = payload["_language_name"]
    if not result._qwen_align and payload.get("_qwen_align"):
        result._qwen_align = True
    if not result._provider_words and payload.get("_provider_words"):
        result._provider_words = True
    if (not result._segments_from_provider_words
            and payload.get("_segments_from_provider_words")):
        result._segments_from_provider_words = True
    for key in _HIDDEN_BACKEND_KEYS + _HIDDEN_STATUS_KEYS:
        payload.pop(key, None)


@dataclass
class Result:
    """The outcome of a Pipeline run or one stage.

    Public fields are payload, speaker_embeddings, diarization_status and
    alignment_status. Backend facts are kept privately and never appear in
    the payload or in payload serialization.
    """

    payload: Dict[str, Any] = field(default_factory=dict)
    speaker_embeddings: Optional[Dict[str, Any]] = None
    diarization_status: Optional[Dict[str, Any]] = None
    alignment_status: Optional[Dict[str, Any]] = None
    _asr_backend: Optional[str] = field(default=None, repr=False)
    _language_name: Optional[str] = field(default=None, repr=False)
    _qwen_align: bool = field(default=False, repr=False)
    _provider_words: bool = field(default=False, repr=False)
    _segments_from_provider_words: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        hidden = _HIDDEN_BACKEND_KEYS + _HIDDEN_STATUS_KEYS
        if any(key in self.payload for key in hidden):
            self.payload = dict(self.payload)
        _absorb_hidden_payload(self)


@dataclass(frozen=True)
class PipelineRequest:
    """The execution parameters of one Pipeline run."""

    model: Optional[str] = None
    language: Optional[str] = None
    task: str = "transcribe"
    initial_prompt: Optional[str] = None
    hotwords: Optional[str] = None
    word_timestamps: bool = True
    should_diarize: bool = True
    num_speakers: Optional[int] = None
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    return_speaker_embeddings: bool = False


class StageExecutor(Protocol):
    """The stage operations the planner calls, local or remote."""

    async def transcribe(
        self, audio: Any, request: PipelineRequest, need_word_timestamps: bool
    ) -> Result:
        ...

    async def align(self, audio: Any, result: Result) -> Result:
        ...

    async def diarize(
        self, audio: Any, result: Result, request: PipelineRequest
    ) -> Result:
        ...


def _clean_result(result: Result, strip_words: bool = False) -> Result:
    _absorb_hidden_payload(result)
    payload = result.payload
    if strip_words:
        payload.pop("word_segments", None)
        for segment in payload.get("segments") or []:
            if isinstance(segment, dict):
                segment.pop("words", None)
    return result


async def run_pipeline(
    audio: Any,
    request: PipelineRequest,
    executor: StageExecutor,
    on_stage: Optional[Callable[[str], None]] = None,
) -> Result:
    """Run the stages a request needs through the executor."""
    def started(stage: str) -> None:
        if on_stage is not None:
            on_stage(stage)

    if request.task == DIARIZE_TASK:
        started("diarize")
        result = await executor.diarize(
            audio, Result(payload={"task": DIARIZE_TASK}), request
        )
        return _clean_result(result)

    started("whisper")
    result = await executor.transcribe(
        audio, request, request.word_timestamps or request.should_diarize
    )
    _absorb_hidden_payload(result)

    # Qwen3 and text-only external results have coarse segments, so speaker
    # assignment needs word-level timestamps even when the caller did not ask
    # for them. Provider words also serve speaker assignment.
    internally_aligned = (
        result._asr_backend == "qwen3"
        or result._qwen_align
        or result._provider_words
    )
    provider_status = None
    if request.word_timestamps or (request.should_diarize and internally_aligned):
        if result._provider_words and not result._qwen_align:
            provider_status = {"status": "ok", "source": "provider"}
            result.alignment_status = provider_status
        else:
            started("align")
            result = await executor.align(audio, result)

    if request.should_diarize:
        started("diarize")
        result = await executor.diarize(audio, result, request)

    if provider_status is not None and result.alignment_status is None:
        result.alignment_status = provider_status
    return _clean_result(
        result,
        strip_words=not request.word_timestamps and internally_aligned,
    )


def _sanitize_float_values(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sanitize_float_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_float_values(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, numbers.Real) and not isinstance(value, int):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    if hasattr(value, "tolist") and callable(value.tolist):
        return _sanitize_float_values(value.tolist())
    return value


def encode_result(result: Result) -> Dict[str, Any]:
    """Serialize a Result to the stored Job result envelope."""
    stored_result = {
        key: value
        for key, value in result.payload.items()
        if key not in _HIDDEN_BACKEND_KEYS and key not in _HIDDEN_STATUS_KEYS
    }
    if result.alignment_status is not None:
        stored_result["_alignment"] = result.alignment_status
    if result.diarization_status is not None:
        stored_result["_diarization"] = result.diarization_status
    return {
        "result": stored_result,
        "speaker_embeddings": _sanitize_float_values(result.speaker_embeddings),
    }


def decode_result(stored: Dict[str, Any]) -> Result:
    """Read a stored Job result envelope, including legacy status placement."""
    stored_result = stored.get("result") or {}
    payload = {
        key: value
        for key, value in stored_result.items()
        if key not in _HIDDEN_BACKEND_KEYS and key not in _HIDDEN_STATUS_KEYS
    }
    return Result(
        payload=payload,
        speaker_embeddings=stored.get("speaker_embeddings"),
        diarization_status=stored_result.get("_diarization"),
        alignment_status=stored_result.get("_alignment"),
    )


__all__ = [
    "DIARIZE_TASK",
    "PipelineRequest",
    "Result",
    "StageExecutor",
    "decode_result",
    "encode_result",
    "run_pipeline",
]
