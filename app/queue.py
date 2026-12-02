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


# Most requests that may wait for the GPU at once; 0 (or less) means no limit.
MAX_QUEUE_SIZE = max(0, _env_int("MAX_QUEUE_SIZE", 32))
GPU_CONCURRENCY = _env_int("GPU_CONCURRENCY", 1)

# Told to a refused client.  The server cannot know when the GPU will be free.
QUEUE_RETRY_AFTER_SECONDS = 1

# Thread pool for running blocking pipeline calls without blocking the event loop
_executor = ThreadPoolExecutor(max_workers=GPU_CONCURRENCY)
_gpu_semaphore: Optional[asyncio.Semaphore] = None

# Metrics counters
_requests_queued = 0
_requests_in_flight = 0


class QueueFull(Exception):
    """Raised instead of queueing when MAX_QUEUE_SIZE requests already wait."""

    def __init__(self, max_queue_size: int, retry_after: int = QUEUE_RETRY_AFTER_SECONDS):
        self.max_queue_size = max_queue_size
        self.retry_after = retry_after
        super().__init__(
            f"Transcription queue is full ({max_queue_size} requests waiting); "
            f"retry after {retry_after}s"
        )


def _get_semaphore() -> asyncio.Semaphore:
    global _gpu_semaphore
    if _gpu_semaphore is None:
        _gpu_semaphore = asyncio.Semaphore(GPU_CONCURRENCY)
    return _gpu_semaphore


async def run_in_queue(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """
    Submit a blocking function to run on the GPU with backpressure.

    Acquires the GPU semaphore, then runs ``fn(*args, **kwargs)`` in a
    thread-pool executor so the event loop stays responsive.

    A request that would be the (MAX_QUEUE_SIZE + 1)-th waiter raises
    QueueFull straight away instead of waiting.  In-flight requests do not
    count against the limit.
    """
    global _requests_queued, _requests_in_flight

    sem = _get_semaphore()
    # Checked before the counter grows, so a refused request takes no slot.
    if MAX_QUEUE_SIZE > 0 and _requests_queued >= MAX_QUEUE_SIZE:
        raise QueueFull(MAX_QUEUE_SIZE)

    _requests_queued += 1
    logger.debug(f"Queue: {_requests_queued} waiting, {_requests_in_flight} in flight")

    try:
        await sem.acquire()
    except BaseException:
        # Cancelled while waiting: release the slot it was holding.
        _requests_queued -= 1
        raise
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
        "gpu_concurrency": GPU_CONCURRENCY,
        "max_queue_size": MAX_QUEUE_SIZE,
    }
