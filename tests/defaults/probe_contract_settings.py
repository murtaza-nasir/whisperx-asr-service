"""Print, as JSON, how the settings in the contract matrix resolve.

Run in a fresh interpreter (tests/defaults/test_settings_contract.py does
this) with tests/e2e/stubs first on PYTHONPATH and the app root after it,
the pattern used by probe_settings.py and probe_numeric_settings.py.
Only modules that import without Ray or a GPU are probed here:
app.pipeline (on the stand-in ML packages), app.main, app.health,
app.admission, app.jobs/app.audio_io, app.queue, app.external_backend,
app.qwen3_backend, app.watchdog, app.ray_settings (os only; its _replicas
helper is the num_cpus path, not the Ray deployment constants) and
app.logging_setup. app.serve_deployments imports ray.serve, which the
stand-ins do not provide, so its settings are asserted at declaration
level in the test instead of being probed.

Warnings go to stderr (basicConfig is installed before any app import)
so the caller can check that a bad value was reported by name. The
logging section runs last because setup_logging replaces the root
handlers. Each section records an import_error instead of crashing, so
a failure names the module that could not be imported.
"""

import json
import logging
import sys

logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

result = {}


def _run(name, build):
    try:
        result[name] = build()
    except Exception as exc:  # reported, not hidden
        result[name] = {"import_error": f"{type(exc).__name__}: {exc}"}


def _pipeline():
    from app import pipeline as p

    return {
        "device": p.DEVICE,
        "compute_type": p.COMPUTE_TYPE,
        "batch_size": p.BATCH_SIZE,
        "align_device": p.ALIGN_DEVICE,
        "cache_dir": p.CACHE_DIR,
        "preload_model": p.PRELOAD_MODEL,
        "default_model": p.DEFAULT_MODEL,
        "asr_backend": p.ASR_BACKEND,
        "diarize_on_error": p.DIARIZE_ON_ERROR,
        "max_loaded_models": p.MAX_LOADED_MODELS,
        "model_keep_alive_seconds": p.MODEL_KEEP_ALIVE_SECONDS,
        "model_eviction_interval_seconds": p.MODEL_EVICTION_INTERVAL_SECONDS,
        "clear_gpu_after_transcribe": p.CLEAR_GPU_AFTER_TRANSCRIBE,
        "diarize_clustering_threshold": p.DIARIZE_CLUSTERING_THRESHOLD,
        "diarize_min_duration_off": p.DIARIZE_MIN_DURATION_OFF,
        "diarize_param_overrides": p.DIARIZE_PARAM_OVERRIDES,
        "diarize_fill_nearest": p.DIARIZE_FILL_NEAREST,
        "vad_method": p.VAD_METHOD,
        "vad_onset": p.VAD_ONSET,
        "vad_offset": p.VAD_OFFSET,
        "resegment_by_speaker": p.RESEGMENT_BY_SPEAKER,
    }


def _main():
    import app.main as m

    return {"max_file_size_mb": m.MAX_FILE_SIZE_MB, "serve_mode": m.SERVE_MODE}


def _health():
    from app import health

    return {
        "health_min_shm_free_pct": health.HEALTH_MIN_SHM_FREE_PCT,
        "health_min_disk_free_mb": health.HEALTH_MIN_DISK_FREE_MB,
        "health_stage_timeout_seconds": health.HEALTH_STAGE_TIMEOUT_SECONDS,
    }


def _admission():
    from app import admission

    return admission.AdmissionController.from_env().settings()


def _jobs():
    from app import audio_io, jobs

    return {
        "job_dir": audio_io.JOB_DIR,
        "job_ttl_seconds": audio_io.JOB_TTL_SECONDS,
        "job_result_ttl_seconds": jobs.result_ttl_seconds(),
        "max_async_jobs": jobs.max_async_jobs(),
        "async_jobs_enabled": jobs.async_jobs_enabled(),
        "jobs_list_enabled": jobs.jobs_list_enabled(),
    }


def _queue():
    from app import queue

    return {
        "gpu_concurrency": queue.GPU_CONCURRENCY,
        "max_queue_size": queue.MAX_QUEUE_SIZE,
    }


def _external():
    from app import external_backend as e

    return {
        "mode": e.MODE,
        "chunk_seconds": e.CHUNK_SECONDS,
        "timeout_seconds": e.TIMEOUT_SECONDS,
        "aligner": e.ALIGNER,
    }


def _qwen3():
    from app import qwen3_backend as q

    return {
        "chunk_seconds": q.CHUNK_SECONDS,
        "device": q.DEVICE,
        "asr_model_id": q.ASR_MODEL_ID,
        "aligner_model_id": q.ALIGNER_MODEL_ID,
        "default_context": q.DEFAULT_CONTEXT,
    }


def _watchdog():
    from app.watchdog import Watchdog

    dog = Watchdog(["true"])
    return {
        "enabled": dog.enabled,
        "interval": dog.interval,
        "timeout": dog.timeout,
        "failures": dog.max_failures,
        "shm_max_used": dog.shm_max_used,
        "shm_failures": dog.shm_max_failures,
        "stop_timeout": dog.stop_timeout,
        "url": dog.url,
        "shm_path": dog.shm_path,
    }


def _ray_settings():
    from app.ray_settings import _replicas

    names = ("NUM_GPU_REPLICAS", "WHISPER_NUM_REPLICAS",
             "ALIGN_NUM_REPLICAS", "DIARIZE_NUM_REPLICAS")
    return {name: _replicas(name) for name in names}


def _logging():
    from app.logging_setup import resolve_level, setup_logging

    try:
        env_resolve = resolve_level()
    except ValueError as exc:
        env_resolve = {"error": f"ValueError: {exc}"}
    return {
        "env_resolve": env_resolve,
        "env_setup": setup_logging(),
        "arg_debug": resolve_level("DEBUG"),
        "arg_warn": resolve_level("WARN"),
        "arg_empty": resolve_level(""),
    }


_run("pipeline", _pipeline)
_run("main", _main)
_run("health", _health)
_run("admission", _admission)
_run("jobs", _jobs)
_run("queue", _queue)
_run("external", _external)
_run("qwen3", _qwen3)
_run("watchdog", _watchdog)
_run("ray_settings", _ray_settings)
_run("logging", _logging)

print(json.dumps(result))
