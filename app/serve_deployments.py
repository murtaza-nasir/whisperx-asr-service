"""
Ray Serve deployment classes for the WhisperX pipeline.

Stages receive the path of a decoded job file (see app/audio_io.py) and load
the audio themselves, so the audio never passes through the Ray object store.
Arrays are still accepted. Blocking model work runs in a worker thread, one
item at a time per replica, so health checks and pings answer during long
calls.

Two strategies are available (selected via PIPELINE_STRATEGY env var):

  replicate (default) -- FullPipelineDeployment runs all 3 stages on one GPU.
      One replica per GPU, no cross-GPU data transfer.  Set NUM_GPU_REPLICAS
      to the number of GPUs.

  split -- Separate WhisperDeployment / AlignDeployment / DiarizeDeployment
      with fractional GPU allocation.  Useful when you want independent
      scaling per stage.
"""

import os
import asyncio
import functools
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, List, Tuple, Union

import torch
import numpy as np
from ray import serve

from app.pipeline import (
    run_pipeline as _run_pipeline,
    transcribe as _transcribe,
    align as _align,
    diarize as _diarize,
    load_whisper_model,
    load_align_model,
    load_diarize_pipeline,
    preload_whisper_model,
    DEFAULT_MODEL,
    HF_TOKEN,
    _env_int,
    _whisper_models,
)
from app import cancellation
from app.audio_io import as_audio_array

AudioInput = Union[str, np.ndarray]

def _attach_serve_handlers_to_app_logger():
    """
    Make `app.*` log records visible in Ray Serve's per-replica log file.

    Ray Serve configures only the `ray.serve` logger and disables propagation,
    so any log emitted by `app.pipeline`, `app.serve_deployments`, etc. inside
    a deployment worker has no handler attached and is silently dropped.
    Copying the active handlers from `ray.serve` onto the `app` logger fixes
    this without changing where Ray writes its own logs.

    Call this from each deployment's __init__ -- by then Ray Serve has already
    configured the `ray.serve` logger for this replica.
    """
    serve_logger = logging.getLogger("ray.serve")
    app_logger = logging.getLogger("app")
    if app_logger.handlers:
        return
    for h in serve_logger.handlers:
        app_logger.addHandler(h)
    app_logger.setLevel(logging.INFO)
    app_logger.propagate = False


logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    """Float env var; unset, empty or unparseable values give the default.
    (Same rule as app.health._env_float; the pipeline helper of this name
    has a range-check signature and is not reusable here.)"""
    value = (os.getenv(name) or "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        logger.warning(f"{name}={value!r} is not a number; using {default}")
        return default


def _env_int_at_least(name: str, default: int, minimum: int) -> int:
    value = _env_int(name, default)
    if value < minimum:
        logger.warning(f"{name}={value!r} is below {minimum}; using {minimum}")
        return minimum
    return value


def _env_float_at_least(name: str, default: float, minimum: float) -> float:
    value = _env_float(name, default)
    if value < minimum:
        logger.warning(f"{name}={value!r} is below {minimum}; using {minimum}")
        return minimum
    return value


def _env_gpu_fraction(name: str, default: float) -> float:
    """GPU fraction env var; values outside (0, 1] fall back to the default."""
    value = _env_float(name, default)
    if not 0 < value <= 1:
        logger.warning(f"{name}={value!r} is outside 0-1; using {default}")
        return default
    return value


# Batch configuration from env
WHISPER_BATCH_SIZE = _env_int_at_least("WHISPER_BATCH_SIZE", 4, 1)
ALIGN_BATCH_SIZE = _env_int_at_least("ALIGN_BATCH_SIZE", 8, 1)
DIARIZE_BATCH_SIZE = _env_int_at_least("DIARIZE_BATCH_SIZE", 2, 1)
# Seconds a stage waits for more requests before it runs the batch it has.
#
# The default is 0, which runs whatever has arrived without waiting.  A batch
# is executed one item at a time (see `_StageWorker._run_items`), so collecting
# a second request does not make the two run together; it only delays the
# first one by this timeout at every stage it passes through.  The setting is
# kept so that a nonzero wait is available if stage execution is ever made
# parallel.
BATCH_WAIT_TIMEOUT = _env_float_at_least("BATCH_WAIT_TIMEOUT", 0.0, 0.0)
DIARIZE_BATCH_WAIT_TIMEOUT = _env_float_at_least(
    "DIARIZE_BATCH_WAIT_TIMEOUT", BATCH_WAIT_TIMEOUT, 0.0
)

# Replica counts -- per-stage overrides fall back to the shared default.
# NUM_GPU_REPLICAS is parsed once here; the per-stage overrides and the
# FullPipelineDeployment decorator below all use this value.
NUM_GPU_REPLICAS = _env_int_at_least("NUM_GPU_REPLICAS", 1, 1)
WHISPER_NUM_REPLICAS = _env_int_at_least("WHISPER_NUM_REPLICAS", NUM_GPU_REPLICAS, 1)
ALIGN_NUM_REPLICAS = _env_int_at_least("ALIGN_NUM_REPLICAS", NUM_GPU_REPLICAS, 1)
DIARIZE_NUM_REPLICAS = _env_int_at_least("DIARIZE_NUM_REPLICAS", NUM_GPU_REPLICAS, 1)

# GPU fractions for the split deployments. Values outside (0, 1] fall back
# to the default instead of being clamped to a boundary nobody chose.
WHISPER_GPU_FRACTION = _env_gpu_fraction("WHISPER_GPU_FRACTION", 0.5)
ALIGN_GPU_FRACTION = _env_gpu_fraction("ALIGN_GPU_FRACTION", 0.3)
DIARIZE_GPU_FRACTION = _env_gpu_fraction("DIARIZE_GPU_FRACTION", 0.2)

PIPELINE_STRATEGY = os.getenv("PIPELINE_STRATEGY") or "replicate"
if PIPELINE_STRATEGY not in ("split", "replicate"):
    logger.warning(
        f"PIPELINE_STRATEGY={PIPELINE_STRATEGY!r} is not split or replicate; "
        "using replicate"
    )
    PIPELINE_STRATEGY = "replicate"

# Requests a stage replica accepts at once. Each replica runs one item at a
# time; the second slot keeps the next request ready. Requests beyond this
# wait in the ingress, which holds only the job file path.
STAGE_MAX_ONGOING_REQUESTS = max(1, _env_int("STAGE_MAX_ONGOING_REQUESTS", 2))
PIPELINE_MAX_ONGOING_REQUESTS = max(1, _env_int("PIPELINE_MAX_ONGOING_REQUESTS", 5))

# The full pipeline asks Ray for one GPU per replica. On a CPU-only node
# there is no GPU to schedule, so ask for none.
_FULL_PIPELINE_GPUS = 0.0 if os.getenv("DEVICE", "").strip().lower() == "cpu" else 1.0


class _StageWorker:
    """Runs blocking stage calls in a worker thread, one at a time, so the
    replica's event loop stays free for health checks and pings."""

    def _init_worker(self, name: str):
        self._name = name
        self._lock = asyncio.Lock()
        self._busy = 0
        self._executor: Optional[ThreadPoolExecutor] = None

    def _get_executor(self) -> ThreadPoolExecutor:
        # One long-lived thread per replica. torch's CPU thread count is a
        # per-thread setting; the worker starts with the count of the
        # replica's event-loop thread, where stage work ran before, so CPU
        # stages keep their speed. Together with the lock in _run_blocking,
        # this runs a replica's calls one at a time; concurrency across
        # requests comes from running more replicas of the stage.
        if self._executor is None:
            threads = torch.get_num_threads()
            logger.info(f"{self._name} stage: worker thread with {threads} torch threads")
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix=f"{self._name}-stage",
                initializer=torch.set_num_threads, initargs=(threads,),
            )
        return self._executor

    async def _run_blocking(self, fn, *args, **kwargs):
        async with self._lock:
            self._busy += 1
            try:
                loop = asyncio.get_running_loop()
                return await loop.run_in_executor(
                    self._get_executor(), functools.partial(fn, *args, **kwargs))
            finally:
                self._busy -= 1

    async def _run_items(self, fn, items):
        """Run fn(*item) for each item; an exception is returned in place of
        that item's result so one failure does not fail the whole batch."""
        out = []
        for item in items:
            try:
                out.append(await self._run_blocking(fn, *item))
            except Exception as e:  # returned, then raised for that caller only
                out.append(e)
        return out

    async def ping(self) -> dict:
        return {
            "stage": self._name,
            "ready": getattr(self, "_ready", True),
            "busy": self._busy > 0,
            "loaded_models": list(_whisper_models.keys()),
        }


def _raise_if_error(value):
    if isinstance(value, BaseException):
        raise value
    return value


def _transcribe_path(audio, model_name, language, task, prompt, hotwords):
    with cancellation.watching(audio):
        return _transcribe(as_audio_array(audio), model_name=model_name, language=language,
                           task=task, initial_prompt=prompt, hotwords=hotwords)


def _align_path(audio, result):
    with cancellation.watching(audio):
        return _align(as_audio_array(audio), result)


def _diarize_path(audio, result, num_spk, min_spk, max_spk, ret_emb):
    with cancellation.watching(audio):
        return _diarize(as_audio_array(audio), result, num_speakers=num_spk,
                        min_speakers=min_spk, max_speakers=max_spk,
                        return_speaker_embeddings=ret_emb)


def _run_pipeline_path(audio, **kwargs):
    with cancellation.watching(audio):
        return _run_pipeline(as_audio_array(audio), **kwargs)


# ======================================================================
# Replicate strategy -- full pipeline on each GPU
# ======================================================================

@serve.deployment(
    num_replicas=NUM_GPU_REPLICAS,
    ray_actor_options={"num_gpus": _FULL_PIPELINE_GPUS},
    # Model loading (Whisper + diarization) takes 30-120s per replica.
    # Give replicas enough time to initialise before Ray marks them unhealthy.
    health_check_period_s=30,
    health_check_timeout_s=300,
    # Allow the proxy to queue a few requests per replica so it never gets
    # "failed to route" errors, but keep it small -- each pipeline run is
    # 30-60s of sequential GPU work, so large queues just add tail latency.
    max_ongoing_requests=PIPELINE_MAX_ONGOING_REQUESTS,
)
class FullPipelineDeployment(_StageWorker):
    """Runs the complete 3-stage pipeline on a single GPU.

    No @serve.batch here -- _run_pipeline processes one audio file at a time
    through 3 sequential GPU stages.  Batching would just serialize multiple
    files inside one call, inflating tail latency (request #4 waits for #1-3).
    Instead we let Ray Serve route each request to whichever replica is free.
    """

    def __init__(self):
        _attach_serve_handlers_to_app_logger()
        self._init_worker("pipeline")
        self._ready = False

        # Log which GPU this replica landed on
        if torch.cuda.is_available():
            gpu_id = torch.cuda.current_device()
            gpu_name = torch.cuda.get_device_name(gpu_id)
            logger.info(
                f"FullPipelineDeployment: initialising on cuda:{gpu_id} ({gpu_name}), "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}"
            )

        # Never fatal: a bad PRELOAD_MODEL is logged and the replica still
        # starts (it used to raise here and crash-loop the replica).
        preload_whisper_model("FullPipelineDeployment")
        if HF_TOKEN:
            logger.info("FullPipelineDeployment: preloading diarization pipeline")
            load_diarize_pipeline()

        self._ready = True
        logger.info("FullPipelineDeployment: initialisation complete, ready to serve")

    def check_health(self):
        if not self._ready:
            raise RuntimeError("Replica still initialising")

    async def run(
        self,
        audio: AudioInput,
        model_name: Optional[str] = None,
        language: Optional[str] = None,
        task: str = "transcribe",
        initial_prompt: Optional[str] = None,
        hotwords: Optional[str] = None,
        word_timestamps: bool = True,
        should_diarize: bool = True,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        return_speaker_embeddings: bool = False,
    ) -> Tuple[dict, Optional[dict]]:
        return await self._run_blocking(
            _run_pipeline_path,
            audio,
            model_name=model_name,
            language=language,
            task=task,
            initial_prompt=initial_prompt,
            hotwords=hotwords,
            word_timestamps=word_timestamps,
            should_diarize=should_diarize,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            return_speaker_embeddings=return_speaker_embeddings,
        )


# ======================================================================
# Split strategy -- separate deployments per stage
# ======================================================================


@serve.deployment(
    num_replicas=WHISPER_NUM_REPLICAS,
    ray_actor_options={"num_gpus": WHISPER_GPU_FRACTION},
    health_check_period_s=30,
    health_check_timeout_s=300,
    max_ongoing_requests=STAGE_MAX_ONGOING_REQUESTS,
)
class WhisperDeployment(_StageWorker):
    """Stage 1: Transcription via WhisperX."""

    def __init__(self):
        _attach_serve_handlers_to_app_logger()
        self._init_worker("whisper")
        self._ready = False
        if torch.cuda.is_available():
            gpu_id = torch.cuda.current_device()
            logger.info(
                f"WhisperDeployment: initialising on cuda:{gpu_id}, "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}"
            )
        preload_whisper_model("WhisperDeployment")
        self._ready = True

    def check_health(self):
        if not self._ready:
            raise RuntimeError("Replica still initialising")

    @serve.batch(max_batch_size=min(WHISPER_BATCH_SIZE, STAGE_MAX_ONGOING_REQUESTS),
                 batch_wait_timeout_s=BATCH_WAIT_TIMEOUT)
    async def transcribe_batch(
        self,
        audios: List[AudioInput],
        model_names: List[str],
        languages: List[Optional[str]],
        tasks: List[str],
        initial_prompts: List[Optional[str]],
        hotwords_list: List[Optional[str]],
    ) -> List[dict]:
        return await self._run_items(_transcribe_path, zip(
            audios, model_names, languages, tasks, initial_prompts, hotwords_list
        ))

    async def transcribe(
        self,
        audio: AudioInput,
        model_name: Optional[str] = None,
        language: Optional[str] = None,
        task: str = "transcribe",
        initial_prompt: Optional[str] = None,
        hotwords: Optional[str] = None,
    ) -> dict:
        return _raise_if_error(await self.transcribe_batch(
            audio, model_name, language, task, initial_prompt, hotwords
        ))


@serve.deployment(
    num_replicas=ALIGN_NUM_REPLICAS,
    ray_actor_options={"num_gpus": ALIGN_GPU_FRACTION},
    health_check_period_s=30,
    health_check_timeout_s=300,
    max_ongoing_requests=STAGE_MAX_ONGOING_REQUESTS,
)
class AlignDeployment(_StageWorker):
    """Stage 2: Wav2Vec2 word-level alignment."""

    def __init__(self):
        _attach_serve_handlers_to_app_logger()
        self._init_worker("align")
        self._ready = True

    @serve.batch(max_batch_size=min(ALIGN_BATCH_SIZE, STAGE_MAX_ONGOING_REQUESTS),
                 batch_wait_timeout_s=BATCH_WAIT_TIMEOUT)
    async def align_batch(
        self,
        audios: List[AudioInput],
        results: List[dict],
    ) -> List[dict]:
        return await self._run_items(_align_path, zip(audios, results))

    async def align(self, audio: AudioInput, result: dict) -> dict:
        return _raise_if_error(await self.align_batch(audio, result))


@serve.deployment(
    num_replicas=DIARIZE_NUM_REPLICAS,
    ray_actor_options={"num_gpus": DIARIZE_GPU_FRACTION},
    health_check_period_s=30,
    health_check_timeout_s=300,
    max_ongoing_requests=STAGE_MAX_ONGOING_REQUESTS,
)
class DiarizeDeployment(_StageWorker):
    """Stage 3: Pyannote speaker diarization."""

    def __init__(self):
        _attach_serve_handlers_to_app_logger()
        self._init_worker("diarize")
        self._ready = False
        if torch.cuda.is_available():
            gpu_id = torch.cuda.current_device()
            logger.info(
                f"DiarizeDeployment: initialising on cuda:{gpu_id}, "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}"
            )
        if HF_TOKEN:
            logger.info("DiarizeDeployment: preloading diarization pipeline")
            load_diarize_pipeline()
        self._ready = True

    def check_health(self):
        if not self._ready:
            raise RuntimeError("Replica still initialising")

    @serve.batch(
        max_batch_size=min(DIARIZE_BATCH_SIZE, STAGE_MAX_ONGOING_REQUESTS),
        batch_wait_timeout_s=DIARIZE_BATCH_WAIT_TIMEOUT,
    )
    async def diarize_batch(
        self,
        audios: List[AudioInput],
        results: List[dict],
        num_speakers_list: List[Optional[int]],
        min_speakers_list: List[Optional[int]],
        max_speakers_list: List[Optional[int]],
        return_embeddings_list: List[bool],
    ) -> List[Tuple[dict, Optional[dict]]]:
        return await self._run_items(_diarize_path, zip(
            audios, results, num_speakers_list, min_speakers_list,
            max_speakers_list, return_embeddings_list,
        ))

    async def diarize(
        self,
        audio: AudioInput,
        result: dict,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        return_speaker_embeddings: bool = False,
    ) -> Tuple[dict, Optional[dict]]:
        return _raise_if_error(await self.diarize_batch(
            audio, result, num_speakers, min_speakers,
            max_speakers, return_speaker_embeddings,
        ))
