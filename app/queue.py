"""
Simple async queue with GPU semaphore for running without Ray.

Provides backpressure and ensures only one pipeline invocation runs on the GPU
at a time.  Used when SERVE_MODE=simple (default).
"""

import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)



def _env_int(name: str, default: int) -> int:
    """Integer env var; unset, empty or unparseable values give the default.
    (Same rule as app.pipeline._env_int; kept local so this module stays
    free of the ML imports.)"""
    value = (os.getenv(name) or "").strip()
    try:
        return int(value) if value else default
    except ValueError:
        logger.warning(f"{name}={value!r} is not an integer; using {default}")
        return default


MAX_QUEUE_SIZE = _env_int("MAX_QUEUE_SIZE", 32)
GPU_CONCURRENCY = _env_int("GPU_CONCURRENCY", 1)
if GPU_CONCURRENCY < 1:
    logger.warning(f"GPU_CONCURRENCY={GPU_CONCURRENCY!r} is below 1; using 1")
    GPU_CONCURRENCY = 1

# Thread pool for running blocking pipeline calls without blocking the event loop
_executor = ThreadPoolExecutor(max_workers=GPU_CONCURRENCY)
_gpu_semaphore: Optional[asyncio.Semaphore] = None

# Metrics counters
_requests_queued = 0
_requests_in_flight = 0
_requests_rejected = 0


class QueueFull(Exception):
    """The simple-mode queue already holds MAX_QUEUE_SIZE waiting requests.

    Carries the same fields as AdmissionRejected (reason, retry_after and a
    queue snapshot) so busy_response in app.request_flow can answer it.
    """

    def __init__(self, snapshot: Optional[dict] = None):
        self.reason = "queue_full"
        self.retry_after = 30
        self.snapshot = snapshot if snapshot is not None else get_queue_metrics()
        super().__init__(f"Server busy ({self.reason}); retry after {self.retry_after}s")

    def body(self) -> dict:
        return {
            "error": "busy",
            "reason": self.reason,
            "retry_after": self.retry_after,
            "queue": self.snapshot,
        }


def _get_semaphore() -> asyncio.Semaphore:
    global _gpu_semaphore
    if _gpu_semaphore is None:
        _gpu_semaphore = asyncio.Semaphore(GPU_CONCURRENCY)
    return _gpu_semaphore


async def run_in_queue(fn: Callable[..., Any], *args: Any,
                       enforce_limit: bool = True, **kwargs: Any) -> Any:
    """
    Submit a blocking function to run on the GPU with backpressure.

    Acquires the GPU semaphore, then runs ``fn(*args, **kwargs)`` in a
    thread-pool executor so the event loop stays responsive.

    When ``enforce_limit`` is true and MAX_QUEUE_SIZE is positive, at most
    that many requests may wait for the semaphore (executing requests do
    not count); a further request raises QueueFull at once. MAX_QUEUE_SIZE
    <= 0 means unlimited. Asynchronous jobs pass enforce_limit=False: they
    are already bounded by MAX_ASYNC_JOBS.
    """
    global _requests_queued, _requests_in_flight, _requests_rejected

    sem = _get_semaphore()
    # No await between this check and the increment below, so concurrent
    # coroutines cannot both slip past the limit.
    if enforce_limit and MAX_QUEUE_SIZE > 0 and _requests_queued >= MAX_QUEUE_SIZE:
        _requests_rejected += 1
        logger.warning(
            f"Queue full: {_requests_queued} waiting (max {MAX_QUEUE_SIZE}), "
            f"{_requests_in_flight} in flight; rejecting request "
            f"({_requests_rejected} total rejections)"
        )
        raise QueueFull(snapshot=get_queue_metrics())
    _requests_queued += 1
    logger.debug(f"Queue: {_requests_queued} waiting, {_requests_in_flight} in flight")

    try:
        await sem.acquire()
    finally:
        # Also when the request is cancelled while it waits.
        _requests_queued -= 1
    _requests_in_flight += 1
    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            _executor, lambda: fn(*args, **kwargs)
        )
        return result
    finally:
        _requests_in_flight -= 1
        sem.release()


def get_queue_metrics() -> dict:
    """Return current queue/in-flight counters."""
    return {
        "requests_queued": _requests_queued,
        "requests_in_flight": _requests_in_flight,
        "requests_rejected": _requests_rejected,
        "gpu_concurrency": GPU_CONCURRENCY,
        "max_queue_size": MAX_QUEUE_SIZE,
    }
