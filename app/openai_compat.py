"""
OpenAI-compatible Whisper API endpoints
POST /v1/audio/transcriptions
POST /v1/audio/translations
GET /v1/models
"""

import os
import logging
import time
from typing import Optional, List, Union

from fastapi import APIRouter, File, UploadFile, Form, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse

from app.schemas import (
    ResponseFormat,
    TimestampGranularity,
    TranscriptionWord,
    TranscriptionSegment,
    TranscriptionVerboseJsonResponse,
    OpenAIErrorDetail,
    OpenAIErrorResponse,
)
from app.pipeline import (
    _env_int,
    DEVICE,
    BATCH_SIZE,
    CACHE_DIR,
    DEFAULT_MODEL,
    InvalidModelError,
    InvalidTaskError,
    InvalidLanguageError,
    load_whisper_model,
    clear_gpu_memory,
    format_timestamp,
    list_available_models,
    resolve_model_name,
    validate_task,
    validate_language,
    transcribe as pipeline_transcribe,
    align as pipeline_align,
    _whisper_models as loaded_models,
)
from app.queue import QueueFull, run_in_queue
from app import metrics as prom_metrics
from app.admission import get_controller, AdmissionRejected, AudioTooLong
from app.audio_io import (
    UploadTooLarge, AudioDecodeError, DECODE_ERROR_MESSAGE, load_pcm,
)
from app.request_flow import admitted_job, busy_response, too_large_response

logger = logging.getLogger(__name__)

MAX_FILE_SIZE_MB = _env_int("MAX_FILE_SIZE_MB", 1000)

router = APIRouter(prefix="/v1/audio", tags=["OpenAI Compatible"])
models_router = APIRouter(prefix="/v1", tags=["OpenAI Compatible"])

# Model names (whisper-1 and the other OpenAI-style aliases, canonical
# faster-whisper names, Hugging Face ids) are resolved by
# app.pipeline.resolve_model_name, shared with /asr and Ray Serve mode.


def create_openai_error(
    status_code: int,
    message: str,
    error_type: str = "invalid_request_error",
    param: Optional[str] = None,
    code: Optional[str] = None
) -> JSONResponse:
    """Create OpenAI-compatible error response"""
    error_response = OpenAIErrorResponse(
        error=OpenAIErrorDetail(
            message=message,
            type=error_type,
            param=param,
            code=code
        )
    )
    return JSONResponse(
        status_code=status_code,
        content=error_response.model_dump()
    )


async def openai_validation_error_handler(request: Request, exc: RequestValidationError):
    """Return validation errors on /v1 in the OpenAI error format.

    The endpoint parameters are validated by FastAPI before the handler runs,
    for example a missing `file`, an unknown `response_format` or
    an out-of-range `temperature`. For every other path (/asr, /jobs, /health,
    etc.), the response is the 422 of FastAPI.
    """
    if not request.url.path.startswith("/v1/"):
        return await request_validation_exception_handler(request, exc)

    errors = exc.errors()
    first = errors[0] if errors else {}
    # loc starts with the source ("body", "query", ...), which is not a
    # parameter name.
    location = [str(part) for part in first.get("loc", [])[1:]]
    return create_openai_error(
        400,
        first.get("msg", "Invalid request"),
        param=".".join(location) or None,
    )


_TIMESTAMP_GRANULARITIES_PARAM = "timestamp_granularities[]"
_ALLOWED_TIMESTAMP_GRANULARITIES = frozenset(g.value for g in TimestampGranularity)
_ACCEPTED_TIMESTAMP_GRANULARITIES = ", ".join(sorted(_ALLOWED_TIMESTAMP_GRANULARITIES))


def resolve_timestamp_granularities(
    form_data,
    response_format: ResponseFormat,
) -> Union[List[str], JSONResponse]:
    """Read and validate `timestamp_granularities[]` from a raw multipart form.

    Shared by the simple-mode and the Ray Serve OpenAI endpoints. Returns the
    de-duplicated granularities, or the 400 response. An absent field defaults
    to ["segment"] for `verbose_json`; an empty value is invalid. The values
    are checked before the response format. A field named without the brackets
    is ignored like any other unknown field.
    """
    values = form_data.getlist(_TIMESTAMP_GRANULARITIES_PARAM)
    invalid = [v for v in values if v not in _ALLOWED_TIMESTAMP_GRANULARITIES]
    if invalid:
        shown = ", ".join(repr(v) for v in dict.fromkeys(invalid))
        return create_openai_error(
            400,
            f"Invalid value(s) for '{_TIMESTAMP_GRANULARITIES_PARAM}': {shown}. "
            f"Expected {_ACCEPTED_TIMESTAMP_GRANULARITIES}, one value per field.",
            param=_TIMESTAMP_GRANULARITIES_PARAM,
        )

    if values and response_format != ResponseFormat.VERBOSE_JSON:
        return create_openai_error(
            400,
            f"'{_TIMESTAMP_GRANULARITIES_PARAM}' is accepted only with "
            f"response_format='verbose_json'. Accepted values: "
            f"{_ACCEPTED_TIMESTAMP_GRANULARITIES}.",
            param=_TIMESTAMP_GRANULARITIES_PARAM,
        )

    if not values and response_format == ResponseFormat.VERBOSE_JSON:
        return [TimestampGranularity.SEGMENT.value]
    return list(dict.fromkeys(values))


def format_verbose_json_response(
    result: dict,
    task: str,
    language: str,
    duration: float,
    include_words: bool,
    include_segments: bool
) -> TranscriptionVerboseJsonResponse:
    """Format WhisperX result as OpenAI verbose_json response"""

    full_text = " ".join([
        seg.get("text", "").strip()
        for seg in result.get("segments", [])
    ]).strip()

    segments = []
    if include_segments:
        for idx, seg in enumerate(result.get("segments", [])):
            segments.append(TranscriptionSegment(
                id=idx,
                seek=int(seg.get("start", 0) * 100),
                start=seg.get("start", 0.0),
                end=seg.get("end", 0.0),
                text=seg.get("text", "").strip(),
                tokens=[],
                temperature=0.0,
                avg_logprob=0.0,
                compression_ratio=0.0,
                no_speech_prob=0.0
            ))

    words = None
    if include_words:
        words = []
        word_segments = result.get("word_segments", [])
        if not word_segments:
            for seg in result.get("segments", []):
                word_segments.extend(seg.get("words", []))

        for word_data in word_segments:
            if "word" in word_data and "start" in word_data and "end" in word_data:
                words.append(TranscriptionWord(
                    word=word_data["word"].strip(),
                    start=word_data.get("start", 0.0),
                    end=word_data.get("end", 0.0)
                ))

    return TranscriptionVerboseJsonResponse(
        task=task,
        language=language,
        duration=duration,
        text=full_text,
        segments=segments,
        words=words
    )


def format_srt_response(result: dict) -> str:
    """Format WhisperX result as SRT subtitle format"""
    srt_content = []
    for i, segment in enumerate(result.get("segments", []), 1):
        start_time = format_timestamp(segment.get("start", 0))
        end_time = format_timestamp(segment.get("end", 0))
        text = segment.get("text", "").strip()
        srt_content.append(f"{i}\n{start_time} --> {end_time}\n{text}\n")
    return "\n".join(srt_content)


def format_vtt_response(result: dict) -> str:
    """Format WhisperX result as WebVTT subtitle format"""
    vtt_content = ["WEBVTT\n"]
    for segment in result.get("segments", []):
        start_time = format_timestamp(segment.get("start", 0)).replace(',', '.')
        end_time = format_timestamp(segment.get("end", 0)).replace(',', '.')
        text = segment.get("text", "").strip()
        vtt_content.append(f"{start_time} --> {end_time}\n{text}\n")
    return "\n".join(vtt_content)


def _run_transcribe_and_align(
    audio,
    whisperx_model: str,
    language: Optional[str],
    task: str,
    need_word_timestamps: bool,
    hotwords: Optional[str] = None,
):
    """Blocking helper that runs transcription + optional alignment on GPU.
    `audio` is a decoded job file path or an array."""
    if isinstance(audio, str):
        audio = load_pcm(audio)
    result = pipeline_transcribe(
        audio,
        model_name=whisperx_model,
        language=language,
        task=task,
        hotwords=hotwords,
        need_word_timestamps=need_word_timestamps,
    )
    # With provider word timestamps the result is already aligned; the
    # local aligner must not run again.
    if need_word_timestamps and not result.get("_provider_words"):
        result = pipeline_align(audio, result)
    return result


async def process_audio(
    file: UploadFile,
    model: str,
    language: Optional[str],
    prompt: Optional[str],
    response_format: ResponseFormat,
    temperature: float,
    timestamp_granularities: List[str],
    task: str = "transcribe",
    hotwords: Optional[str] = None,
) -> Union[JSONResponse, PlainTextResponse]:
    """
    Core audio processing function shared by transcriptions and translations endpoints
    """
    try:
        # Validate model: every name /v1/models lists is accepted. The field
        # is optional; without it, the default model of the server is used
        # (see resolve_model_name).
        try:
            whisperx_model = resolve_model_name(model)
        except InvalidModelError as e:
            return create_openai_error(400, str(e), param="model")

        # An unsupported task or language is a client error, refused before the
        # upload is received or queued. The parameter is named in the error.
        try:
            task = validate_task(task)
            language = validate_language(language, task)
        except (InvalidTaskError, InvalidLanguageError) as e:
            param = "task" if isinstance(e, InvalidTaskError) else "language"
            return create_openai_error(
                400, str(e), error_type="invalid_request_error", param=param
            )

        # Validate temperature range
        if temperature < 0 or temperature > 1:
            return create_openai_error(
                400,
                "temperature must be between 0 and 1",
                param="temperature"
            )

        need_word_timestamps = (
            response_format == ResponseFormat.VERBOSE_JSON and
            "word" in timestamp_granularities
        )

        async with admitted_job(file, get_controller(), MAX_FILE_SIZE_MB) as job:
            duration = job.duration
            logger.info(
                f"OpenAI-compat: Processing {file.filename} ({job.size_mb:.1f}MB, "
                f"{duration:.0f}s), model: {whisperx_model}, task: {task}"
            )
            # Run through the async queue
            result = await run_in_queue(
                _run_transcribe_and_align,
                job.pcm_path,
                whisperx_model,
                language,
                task,
                need_word_timestamps,
                hotwords=hotwords or prompt,
            )

        detected_language = result.get("language", language or "en")

        # Format response based on requested format
        if response_format == ResponseFormat.JSON:
            full_text = " ".join([
                seg.get("text", "").strip()
                for seg in result.get("segments", [])
            ]).strip()
            return JSONResponse(content={"text": full_text})

        elif response_format == ResponseFormat.TEXT:
            full_text = " ".join([
                seg.get("text", "").strip()
                for seg in result.get("segments", [])
            ]).strip()
            return PlainTextResponse(content=full_text)

        elif response_format == ResponseFormat.SRT:
            srt_content = format_srt_response(result)
            return PlainTextResponse(content=srt_content, media_type="text/plain")

        elif response_format == ResponseFormat.VTT:
            vtt_content = format_vtt_response(result)
            return PlainTextResponse(content=vtt_content, media_type="text/vtt")

        elif response_format == ResponseFormat.VERBOSE_JSON:
            include_words = "word" in timestamp_granularities
            include_segments = "segment" in timestamp_granularities or not timestamp_granularities

            response = format_verbose_json_response(
                result=result,
                task=task,
                language=detected_language,
                duration=duration,
                include_words=include_words,
                include_segments=include_segments
            )
            return JSONResponse(content=response.model_dump(exclude_none=True))

        return create_openai_error(400, f"Unsupported response format: {response_format}")

    except HTTPException as e:
        return create_openai_error(e.status_code, e.detail)

    except UploadTooLarge as e:
        return too_large_response(e, openai=True)

    except AudioTooLong as e:
        prom_metrics.ADMISSION_REJECTIONS.labels(reason="too_long").inc()
        return too_large_response(e, openai=True, code="audio_too_long")

    except AdmissionRejected as e:
        prom_metrics.ADMISSION_REJECTIONS.labels(reason=e.reason).inc()
        return busy_response(e, openai=True)

    except AudioDecodeError as e:
        logger.warning(f"Audio decode failed: {e}")
        return create_openai_error(
            400,
            DECODE_ERROR_MESSAGE,
            error_type="invalid_request_error",
            param="file",
            code="decode_failed",
        )
    except QueueFull as e:
        return busy_response(e, openai=True)

    except Exception as e:
        logger.error(f"OpenAI-compat error: {str(e)}", exc_info=True)
        return create_openai_error(
            500,
            f"Internal server error: {str(e)}",
            error_type="server_error"
        )


@router.post("/transcriptions")
async def create_transcription(
    request: Request,
    file: UploadFile = File(..., description="Audio file to transcribe"),
    model: str = Form("", description="Model ID (whisper-1, large-v3, etc.); without it, the default model of the server is used"),
    language: Optional[str] = Form(None, description="ISO-639-1 language code"),
    prompt: Optional[str] = Form(None, description="Guidance text/context"),
    hotwords: Optional[str] = Form(None, description="Hotwords/phrases to bias transcription"),
    response_format: ResponseFormat = Form(
        ResponseFormat.JSON,
        description="Output format: json, text, srt, verbose_json, vtt"
    ),
    temperature: float = Form(0.0, ge=0.0, le=1.0, description="Sampling temperature"),
):
    """
    Transcribes audio into the input language.

    OpenAI-compatible endpoint: POST /v1/audio/transcriptions
    """
    form_data = await request.form()
    timestamp_granularities = resolve_timestamp_granularities(form_data, response_format)
    if isinstance(timestamp_granularities, JSONResponse):
        return timestamp_granularities

    return await process_audio(
        file=file,
        model=model,
        language=language,
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
        timestamp_granularities=timestamp_granularities,
        task="transcribe",
        hotwords=hotwords,
    )


@router.post("/translations")
async def create_translation(
    request: Request,
    file: UploadFile = File(..., description="Audio file to translate"),
    model: str = Form("", description="Model ID (whisper-1, large-v3, etc.); without it, the default model of the server is used"),
    prompt: Optional[str] = Form(None, description="Guidance text/context"),
    hotwords: Optional[str] = Form(None, description="Hotwords/phrases to bias transcription"),
    response_format: ResponseFormat = Form(
        ResponseFormat.JSON,
        description="Output format: json, text, srt, verbose_json, vtt"
    ),
    temperature: float = Form(0.0, ge=0.0, le=1.0, description="Sampling temperature"),
):
    """
    Translates audio into English.

    OpenAI-compatible endpoint: POST /v1/audio/translations
    """
    form_data = await request.form()
    timestamp_granularities = resolve_timestamp_granularities(form_data, response_format)
    if isinstance(timestamp_granularities, JSONResponse):
        return timestamp_granularities

    return await process_audio(
        file=file,
        model=model,
        language=None,
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
        timestamp_granularities=timestamp_granularities,
        task="translate",
        hotwords=hotwords,
    )


# Available whisper models. Built from faster_whisper.available_models() so
# this list stays in sync with whatever engine version is installed.
def _build_available_models():
    models = [{"id": "whisper-1", "object": "model", "owned_by": "openai"}]
    for name in list_available_models():
        models.append({"id": name, "object": "model", "owned_by": "whisperx"})
    return models


AVAILABLE_MODELS = _build_available_models()


@models_router.get("/models")
async def list_models():
    """
    List available models.

    OpenAI-compatible endpoint: GET /v1/models
    """
    return {
        "object": "list",
        "data": AVAILABLE_MODELS
    }


@models_router.get("/models/{model_id}")
async def get_model(model_id: str):
    """
    Get details about a specific model.

    OpenAI-compatible endpoint: GET /v1/models/{model_id}
    """
    for model in AVAILABLE_MODELS:
        if model["id"] == model_id:
            return model

    return create_openai_error(
        404,
        f"Model '{model_id}' not found",
        error_type="invalid_request_error",
        code="model_not_found"
    )
