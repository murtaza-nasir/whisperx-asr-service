"""
Settings of the Ray instance that is started in the container.

No ML imports.
"""

import os


def _replicas(name: str) -> int:
    for value in (os.getenv(name), os.getenv("NUM_GPU_REPLICAS")):
        try:
            if value and value.strip():
                return max(1, int(value))
        except ValueError:
            pass
    return 1


def num_cpus() -> int:
    """The CPUs Ray counts with. This only limits what Ray schedules, not what
    a stage may use.

    Ray starts one idle worker process for each CPU it sees, and each worker
    keeps about 40 MB of memory and its own log files. The service needs one
    CPU for each replica and one for the HTTP server, so a machine with 64
    CPUs had about 60 workers without any work.
    """
    stages = sum(_replicas(name) for name in (
        "WHISPER_NUM_REPLICAS", "ALIGN_NUM_REPLICAS", "DIARIZE_NUM_REPLICAS"))
    return max(stages + 3, min(8, os.cpu_count() or 8))
