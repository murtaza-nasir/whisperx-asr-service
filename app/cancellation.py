"""
Stopping the work of a cancelled job.

A stage runs in a worker thread, often in another process, and a thread cannot
be stopped from outside. A cancelled job therefore leaves a marker file next
to its decoded audio, and the stages call check() at the points where they can
stop: before a stage starts and after each batch of the diarization.

No ML imports.
"""

import contextlib
import os
import threading

_local = threading.local()


class JobCancelled(RuntimeError):
    """The job was cancelled while a stage worked on it."""


def marker_path(audio_path: str) -> str:
    return audio_path + ".cancelled"


def request(audio_path: str) -> None:
    """Ask the stages working on this decoded file to stop."""
    try:
        with open(marker_path(audio_path), "w"):
            pass
    except OSError:
        pass  # the stage then runs to its end


@contextlib.contextmanager
def watching(audio):
    """While this thread works on `audio`, check() looks for its marker."""
    previous = getattr(_local, "marker", None)
    _local.marker = marker_path(audio) if isinstance(audio, str) else None
    try:
        yield
    finally:
        _local.marker = previous


def check(*_args, **_kwargs) -> None:
    """Raise JobCancelled when the job of this thread was cancelled. Takes any
    arguments, so it also serves as pyannote's progress hook."""
    marker = getattr(_local, "marker", None)
    if marker and os.path.exists(marker):
        raise JobCancelled("the job was cancelled")
