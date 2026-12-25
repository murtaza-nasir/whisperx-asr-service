"""Malformed numeric settings warn and fall back instead of crashing import.

Each case runs probe_numeric_settings.py in a fresh interpreter on the
stand-in ML packages, the pattern used by test_documented_defaults.py.
Zero and negative values are clamped where the setting has a positive
minimum, non-numeric values fall back to the setting's default, and valid
values are unchanged; every bad value is reported by name on stderr.
app.serve_deployments imports ray.serve, which the stand-in packages do
not provide, so its constants are checked at the source level instead,
in the style of test_the_batch_wait_defaults_to_zero_everywhere.
"""

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
STUBS = os.path.join(REPO_ROOT, "tests", "e2e", "stubs")
# The regression check points this at an older checkout of app/.
APP_ROOT = os.environ.get("WX_APP_ROOT", REPO_ROOT)


def _probe_numeric(overrides):
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR")
           if k in os.environ}
    env.update(overrides)
    env["PYTHONPATH"] = os.pathsep.join([STUBS, APP_ROOT])
    proc = subprocess.run(
        [sys.executable, os.path.join(HERE, "probe_numeric_settings.py")],
        capture_output=True, text=True, env=env, cwd=APP_ROOT, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    for module, entry in report["modules"].items():
        assert "import_error" not in entry, f"{module}: {entry}"
    return report, proc.stderr


# (setting, raw value, probed module, probed field, resolved value, warned)
CASES = [
    # Clamped to the minimum of 1.
    ("GPU_CONCURRENCY", "0", "queue", "gpu_concurrency", 1, True),
    ("GPU_CONCURRENCY", "-2", "queue", "gpu_concurrency", 1, True),
    ("QWEN3_CHUNK_SECONDS", "0", "qwen3_backend", "chunk_seconds", 1, True),
    ("QWEN3_CHUNK_SECONDS", "-5", "qwen3_backend", "chunk_seconds", 1, True),
    ("EXTERNAL_ASR_CHUNK_SECONDS", "0", "external_backend", "chunk_seconds", 1, True),
    ("EXTERNAL_ASR_CHUNK_SECONDS", "-1", "external_backend", "chunk_seconds", 1, True),
    ("EXTERNAL_ASR_TIMEOUT_SECONDS", "0", "external_backend", "timeout_seconds", 1, True),
    ("EXTERNAL_ASR_TIMEOUT_SECONDS", "-10", "external_backend", "timeout_seconds", 1, True),
    # Non-numeric values fall back to the setting's default.
    ("GPU_CONCURRENCY", "abc", "queue", "gpu_concurrency", 1, True),
    ("QWEN3_CHUNK_SECONDS", "abc", "qwen3_backend", "chunk_seconds", 90, True),
    ("EXTERNAL_ASR_CHUNK_SECONDS", "abc", "external_backend", "chunk_seconds", 300, True),
    ("EXTERNAL_ASR_TIMEOUT_SECONDS", "abc", "external_backend", "timeout_seconds", 600, True),
    # Valid values behave exactly as before.
    ("GPU_CONCURRENCY", "3", "queue", "gpu_concurrency", 3, False),
    ("QWEN3_CHUNK_SECONDS", "45", "qwen3_backend", "chunk_seconds", 45, False),
    ("EXTERNAL_ASR_CHUNK_SECONDS", "60", "external_backend", "chunk_seconds", 60, False),
    ("EXTERNAL_ASR_TIMEOUT_SECONDS", "120", "external_backend", "timeout_seconds", 120, False),
]


@pytest.mark.parametrize(
    "setting, raw, module, field, expected, warned",
    CASES,
    ids=[f"{case[0]}={case[1]}" for case in CASES],
)
def test_bad_numeric_settings_warn_and_fall_back(setting, raw, module, field,
                                                 expected, warned):
    overrides = {setting: raw}
    if setting == "EXTERNAL_ASR_CHUNK_SECONDS" and raw == "60":
        # A non-default chunk size warns outside chat mode; pin chat mode
        # so this valid-value case isolates numeric parsing only.
        overrides["EXTERNAL_ASR_MODE"] = "chat"
    report, stderr = _probe_numeric(overrides)
    assert report["modules"][module][field] == expected
    if warned:
        assert setting in stderr, stderr
    else:
        assert setting not in stderr, stderr


def test_the_serve_deployment_settings_use_tolerant_helpers():
    """app.serve_deployments imports ray, so its module constants cannot be
    probed in a subprocess on the stand-ins; check the source instead."""
    with open(os.path.join(REPO_ROOT, "app", "serve_deployments.py"),
              encoding="utf-8") as handle:
        source = handle.read()

    # No raw parses remain, and the shared replica default is parsed once.
    assert "_DEFAULT_REPLICAS" not in source
    assert 'int(os.getenv(' not in source
    assert 'float(os.getenv(' not in source
    assert source.count('"NUM_GPU_REPLICAS"') == 1
    assert "num_replicas=NUM_GPU_REPLICAS" in source

    assert '_env_int_at_least("WHISPER_BATCH_SIZE", 4, 1)' in source
    assert '_env_int_at_least("ALIGN_BATCH_SIZE", 8, 1)' in source
    assert '_env_int_at_least("DIARIZE_BATCH_SIZE", 2, 1)' in source
    assert '_env_float_at_least("BATCH_WAIT_TIMEOUT", 0.0, 0.0)' in source
    assert '"DIARIZE_BATCH_WAIT_TIMEOUT", BATCH_WAIT_TIMEOUT' in source
    assert '_env_int_at_least("NUM_GPU_REPLICAS", 1, 1)' in source
    assert '_env_int_at_least("WHISPER_NUM_REPLICAS", NUM_GPU_REPLICAS, 1)' in source
    assert '_env_int_at_least("ALIGN_NUM_REPLICAS", NUM_GPU_REPLICAS, 1)' in source
    assert '_env_int_at_least("DIARIZE_NUM_REPLICAS", NUM_GPU_REPLICAS, 1)' in source

    # GPU fractions are hoisted into constants the decorators reference.
    assert '_env_gpu_fraction("WHISPER_GPU_FRACTION", 0.5)' in source
    assert '_env_gpu_fraction("ALIGN_GPU_FRACTION", 0.3)' in source
    assert '_env_gpu_fraction("DIARIZE_GPU_FRACTION", 0.2)' in source
    assert '"num_gpus": WHISPER_GPU_FRACTION' in source
    assert '"num_gpus": ALIGN_GPU_FRACTION' in source
    assert '"num_gpus": DIARIZE_GPU_FRACTION' in source
