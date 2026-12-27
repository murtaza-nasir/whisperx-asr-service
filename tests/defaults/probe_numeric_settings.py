"""Print, as JSON, how the tolerant numeric settings resolve.

Run in a fresh interpreter (tests/defaults/test_numeric_env_parsing.py does
this) with tests/e2e/stubs first on PYTHONPATH and the app root after it.
Only modules that import without Ray or a GPU are probed here:
app.queue, app.qwen3_backend and app.external_backend. Warnings are sent
to stderr so the caller can check that a bad value was reported by name.
"""

import json
import logging
import sys

logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

result = {"modules": {}}

try:
    import app.queue as queue

    result["modules"]["queue"] = {"gpu_concurrency": queue.GPU_CONCURRENCY}
except Exception as exc:  # reported, not hidden: the import must not crash
    result["modules"]["queue"] = {"import_error": f"{type(exc).__name__}: {exc}"}

try:
    import app.qwen3_backend as qwen3_backend

    result["modules"]["qwen3_backend"] = {
        "chunk_seconds": qwen3_backend.CHUNK_SECONDS
    }
except Exception as exc:
    result["modules"]["qwen3_backend"] = {
        "import_error": f"{type(exc).__name__}: {exc}"
    }

try:
    import app.external_backend as external_backend

    result["modules"]["external_backend"] = {
        "chunk_seconds": external_backend.CHUNK_SECONDS,
        "timeout_seconds": external_backend.TIMEOUT_SECONDS,
    }
except Exception as exc:
    result["modules"]["external_backend"] = {
        "import_error": f"{type(exc).__name__}: {exc}"
    }

print(json.dumps(result))
