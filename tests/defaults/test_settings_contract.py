"""The settings contract matrix: expected defaults and zero/invalid rules.

Upstream already asserts declaration parity in both directions between
code reads and `.env.example` (tests/unit/test_settings_forwarding.py).
What remained for R15 is the other half: for every setting, the expected
default at each layer (application code when unset, Compose when the
host sets nothing) and the recorded semantics of a zero and of an
invalid/non-numeric value. This file is that executable matrix.

Expected values encode the integrated state after Batches 1-6, not
pristine 0.6.0 where they differ:

- Batch 1: Compose forwards JOB_RESULT_TTL_SECONDS empty, so it
  defaults to (the floored) JOB_TTL_SECONDS at the application layer.
- Batch 4: HEALTH_STAGE_TIMEOUT_SECONDS <= 0 warns and falls back to
  5.0; queued admission bounds warn while MAX_INFLIGHT is 0; external
  chunking warns outside chat mode; invalid ASR_BACKEND /
  EXTERNAL_ASR_MODE / PIPELINE_STRATEGY / SERVE_MODE warn and fall back.
- Batch 5: malformed numerics warn and fall back to the default;
  GPU_CONCURRENCY, chunk/timeout sizes, batch sizes and replicas clamp
  to at least 1; batch waits clamp to at least 0; GPU fractions outside
  (0, 1] fall back to their default instead of clamping.
- Batch 6: Compose forwards unset DEVICE/COMPUTE_TYPE/BATCH_SIZE empty
  and the code treats empty as unset (detection: cuda/float16/16 or
  cpu/int8/2, with an explicit DEVICE driving the other two);
  HF_HOME prefers a host value then CACHE_DIR; PYTHONWARNINGS and
  NLTK_DATA are host-overridable.

The declared set, the template machinery and the exemptions are reused
from tests/unit/test_settings_forwarding.py (template_settings(),
settings_read_by_the_code(), NOT_FORWARDED, TEMPLATE_ONLY) by putting
tests/unit on sys.path, the same trick test_documented_defaults.py
uses for tests/e2e; there is no second scanner here. The only local
pattern extracts environment names from the Compose files themselves.

Settings probed at runtime use probe_contract_settings.py in a fresh
interpreter, the pattern of test_documented_defaults.py. Ray-only
settings (app.serve_deployments imports ray.serve, absent from the
stand-ins) are recorded in the matrix and asserted at declaration
level only, with the reason stated where they are asserted; no
runtime coverage is faked for them.
"""

import json
import os
import re
import subprocess
import sys
from typing import NamedTuple, Optional

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
UNIT_DIR = os.path.join(REPO_ROOT, "tests", "unit")
if UNIT_DIR not in sys.path:
    sys.path.insert(0, UNIT_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "tests", "e2e"))
import test_settings_forwarding as forwarding  # noqa: E402
from compose_env import parse_compose_environment  # noqa: E402

STUBS = os.path.join(REPO_ROOT, "tests", "e2e", "stubs")
# The regression check points this at an older checkout of app/.
APP_ROOT = os.environ.get("WX_APP_ROOT", REPO_ROOT)
COMPOSE_FILES = (
    os.path.join(REPO_ROOT, "docker-compose.yml"),
    os.path.join(REPO_ROOT, "docker-compose.dev.yml"),
)
COMPOSE_ENV_LINE = re.compile(r"^\s*-\s*([A-Za-z_][A-Za-z0-9_]*)=", re.M)


class Contract(NamedTuple):
    name: str
    app_default: str          # application layer when the variable is unset
    compose_default: Optional[str]  # container value when the host sets nothing
    zero: str                 # semantics of an explicit 0
    invalid: str              # semantics of an invalid/non-numeric value
    scope: str
    note: str = ""


def _c(name, app_default, compose_default, zero, invalid, scope, note=""):
    return Contract(name, app_default, compose_default, zero, invalid, scope, note)


# Zero/invalid vocabulary (see the module docstring for the batch that
# sets each rule):
#   off-at-zero      0 (or <= 0 where noted) disables the limit/check
#   clamp-min        numeric value is clamped up to a documented floor
#   fallback-default invalid input warns (where the batch adds a warning)
#                    and resolves to the default; for LOG_LEVEL the
#                    resolver raises and setup falls back to INFO
#   preserved        0 / the raw string is kept as-is
#   unset-like       empty or whitespace is treated as unset
#   enum-fallback    unknown enum warns and resolves to the default
#   flag-on-list     only 1/true/yes/on enable; anything else is off
#   flag-off-list    only 0/false/no/off disable; anything else is on
#   library          parsed (if at all) by an external library, not app code
#   unvalidated-ray  parsed without tolerance in the Ray entrypoint path
CONTRACT = [
    # Device, cache and logging
    _c("HF_TOKEN", "None", "", "not-applicable", "preserved", "all",
       "empty means no token"),
    _c("DEVICE", "detection: cuda if CUDA else cpu", "", "unset-like", "preserved", "all",
       "Batch 6: empty/whitespace is unset; any other string is kept unvalidated"),
    _c("COMPUTE_TYPE", "float16 if DEVICE=cuda else int8", "", "unset-like", "preserved", "all",
       "Batch 6: empty follows the resolved DEVICE"),
    _c("ALIGN_DEVICE", "resolved DEVICE", "", "unset-like", "preserved", "all",
       "empty -> DEVICE; value lowercased"),
    _c("BATCH_SIZE", "16 if DEVICE=cuda else 2", "", "preserved", "fallback-default", "all",
       "Batch 6: empty follows the resolved DEVICE; 0 is kept (no clamp in pipeline)"),
    _c("CACHE_DIR", "/.cache", "/.cache", "preserved", "preserved", "all",
       "plain os.getenv: only unset defaults, an empty string is kept"),
    _c("HF_HOME", "n/a (library)", "/.cache", "library", "library", "library",
       "Batch 6: host HF_HOME wins, otherwise CACHE_DIR; TEMPLATE_ONLY"),
    _c("LOG_LEVEL", "INFO (20)", "INFO", "fallback-default", "fallback-default", "simple",
       "empty -> INFO; unknown name -> setup_logging falls back to INFO with a warning "
       "(resolve_level itself raises)"),
    _c("HF_HUB_OFFLINE", "n/a (library)", "", "library", "library", "library",
       "TEMPLATE_ONLY"),
    _c("PYTHONWARNINGS", "n/a (library)", "ignore::UserWarning", "library", "library", "library",
       "Batch 6: host value wins"),
    _c("NLTK_DATA", "n/a (library)", "/.cache/nltk_data", "library", "library", "library",
       "Batch 6: host value wins; deliberately not tied to CACHE_DIR"),
    # Model selection and upload limits
    _c("PRELOAD_MODEL", "None (no preload)", "", "unset-like", "preserved", "all"),
    _c("DEFAULT_MODEL", "DEFAULT_MODEL or PRELOAD_MODEL or large-v3, canonicalised", "",
       "unset-like", "preserved", "all"),
    _c("OPENAI_WHISPER1_MODEL", "None (the default model)", "", "unset-like", "preserved", "all"),
    _c("ALLOWED_MODELS", "[] (every model allowed)", "", "unset-like", "preserved", "all",
       "comma-split; empty entries dropped; default model always allowed"),
    _c("MAX_LOADED_MODELS", "0", "", "off-at-zero", "fallback-default", "all",
       "0 = no cap; negatives clamp to 0"),
    _c("MAX_FILE_SIZE_MB", "1000", "1000", "off-at-zero", "fallback-default", "all",
       "0 = unlimited: both the middleware and the copy check skip a 0 limit"),
    _c("API_KEY", "'' (no key required)", "", "unset-like", "preserved", "all"),
    # Admission control and jobs. Every limit in this group is off at 0.
    _c("MAX_AUDIO_SECONDS", "0", "0", "off-at-zero", "fallback-default", "all",
       "negatives clamp to 0 in admission's _env_float"),
    _c("MAX_INFLIGHT_AUDIO_SECONDS", "0", "0", "off-at-zero", "fallback-default", "all",
       "the queued bounds and wait below only take effect when this is > 0"),
    _c("MAX_QUEUED_AUDIO_SECONDS", "0", "0", "off-at-zero", "fallback-default", "all",
       "Batch 4: warns at startup that it has no effect while MAX_INFLIGHT is 0"),
    _c("MAX_QUEUED_REQUESTS", "0", "0", "off-at-zero", "fallback-default", "all",
       "Batch 4: warns while MAX_INFLIGHT is 0 (see MAX_QUEUED_AUDIO_SECONDS)"),
    _c("QUEUE_WAIT_TIMEOUT_SECONDS", "0", "0", "off-at-zero", "fallback-default", "all",
       "0 = no wait deadline; Batch 4: warns while MAX_INFLIGHT is 0"),
    _c("JOB_DIR", "tempdir/whisperx-jobs", "/tmp/whisperx-jobs", "unset-like", "preserved", "all"),
    _c("JOB_TTL_SECONDS", "86400", "86400", "clamp-min", "fallback-default", "all",
       "floor 60"),
    _c("ASYNC_JOBS_ENABLED", "True", "true", "not-applicable", "flag-on-list", "all",
       "jobs _env_flag: empty -> True, a value outside 1/true/yes/on -> False"),
    _c("MAX_ASYNC_JOBS", "16", "16", "off-at-zero", "fallback-default", "all",
       "0 = no bound; negatives clamp to 0"),
    _c("JOBS_LIST_ENABLED", "False", "false", "not-applicable", "flag-on-list", "all"),
    _c("JOB_RESULT_TTL_SECONDS", "dynamic: JOB_TTL_SECONDS", "", "clamp-min",
       "fallback-default", "all",
       "Batch 1: Compose empty pass-through, so JOB_TTL_SECONDS moves both TTLs; "
       "floor 60; invalid falls back to the (floored) JOB_TTL_SECONDS"),
    # Health and watchdog
    _c("HEALTH_MIN_SHM_FREE_PCT", "5.0", "5", "off-at-zero", "fallback-default", "all",
       "<= 0 disables the shared-memory reason"),
    _c("HEALTH_MIN_DISK_FREE_MB", "500.0", "500", "off-at-zero", "fallback-default", "all",
       "<= 0 disables the disk reason"),
    _c("HEALTH_STAGE_TIMEOUT_SECONDS", "5.0", "5", "fallback-default", "fallback-default", "ray",
       "Batch 4: <= 0 warns and falls back to 5.0 instead of a permanent stage 503"),
    _c("WATCHDOG_ENABLED", "True", "true", "not-applicable", "flag-off-list", "watchdog",
       "empty -> True; only 0/false/no/off disable; any other value stays on"),
    _c("WATCHDOG_INTERVAL_SECONDS", "30", "30", "clamp-min", "fallback-default", "watchdog",
       "floor 0.1"),
    _c("WATCHDOG_TIMEOUT_SECONDS", "10", "10", "clamp-min", "fallback-default", "watchdog",
       "floor 0.1"),
    _c("WATCHDOG_FAILURES", "6", "6", "clamp-min", "fallback-default", "watchdog", "floor 1"),
    _c("WATCHDOG_STOP_TIMEOUT_SECONDS", "30", "30", "clamp-min", "fallback-default", "watchdog",
       "floor 1.0"),
    _c("WATCHDOG_SHM_MAX_USED_PCT", "98", "98", "preserved", "fallback-default", "watchdog",
       "no floor in Watchdog.__init__: an explicit 0 is kept"),
    _c("WATCHDOG_SHM_FAILURES", "4", "4", "clamp-min", "fallback-default", "watchdog", "floor 1"),
    _c("WATCHDOG_URL", "http://127.0.0.1:9000/health", None, "unset-like", "preserved", "watchdog",
       "TEMPLATE_ONLY/NOT_FORWARDED: not in the Compose environment list; "
       "empty -> default"),
    _c("WATCHDOG_SHM_PATH", "/dev/shm", None, "unset-like", "preserved", "watchdog",
       "TEMPLATE_ONLY/NOT_FORWARDED: not in the Compose environment list; "
       "empty -> default"),
    _c("DIARIZE_ON_ERROR", "flag", "flag", "unset-like", "enum-fallback", "all",
       "unknown value warns and falls back to flag (the pre-existing pattern)"),
    # Idle eviction and pipeline flags
    _c("MODEL_KEEP_ALIVE_SECONDS", "0", "0", "off-at-zero", "fallback-default", "all",
       "<= 0 disables idle eviction entirely"),
    _c("MODEL_EVICTION_INTERVAL_SECONDS", "60", "60", "clamp-min", "fallback-default", "all",
       "floor 30; only matters while MODEL_KEEP_ALIVE_SECONDS > 0"),
    _c("CLEAR_GPU_AFTER_TRANSCRIBE", "True", "true", "not-applicable", "flag-off-list", "simple",
       "whisper path; empty -> True; only 0/false/no/off turn it off"),
    _c("DIARIZE_CLUSTERING_THRESHOLD", "None (pyannote default 0.6)", "", "preserved",
       "preserved", "all", "raw string stored by pipeline; pyannote parses it"),
    _c("DIARIZE_MIN_DURATION_OFF", "None (pyannote default 0.0)", "", "preserved",
       "preserved", "all", "raw string stored by pipeline; pyannote parses it"),
    _c("DIARIZE_PARAM_OVERRIDES", "None (no overrides)", "", "preserved", "preserved", "all",
       "JSON string stored by pipeline; parsed downstream"),
    _c("DIARIZE_FILL_NEAREST", "False", "false", "not-applicable", "flag-on-list", "all"),
    _c("VAD_METHOD", "None (WhisperX default)", "", "unset-like", "enum-fallback", "all",
       "unknown method warns and falls back to the WhisperX default"),
    _c("VAD_ONSET", "None (WhisperX default 0.5)", "", "fallback-default", "fallback-default",
       "all", "only strictly inside (0, 1) is kept; 0 and 1 fall back with a warning"),
    _c("VAD_OFFSET", "None (WhisperX default 0.363)", "", "fallback-default", "fallback-default",
       "all", "only strictly inside (0, 1) is kept; 0 and 1 fall back with a warning"),
    _c("ASR_BACKEND", "whisper", "", "unset-like", "enum-fallback", "all",
       "Batch 4: unknown value warns and falls back to whisper; "
       "whisper/qwen3/external are lowercased"),
    _c("RESEGMENT_BY_SPEAKER", "False", "", "not-applicable", "flag-on-list", "all",
       "always on for the qwen3 backend regardless of this flag"),
    # Qwen3 backend
    _c("QWEN3_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B-hf", "", "unset-like", "preserved", "qwen3-only",
       "empty -> default via _env_or_default"),
    _c("QWEN3_ALIGNER_MODEL", "Qwen/Qwen3-ForcedAligner-0.6B-hf", "", "unset-like", "preserved",
       "qwen3-only", "empty -> default via _env_or_default"),
    _c("QWEN3_CHUNK_SECONDS", "90", "90", "clamp-min", "fallback-default", "qwen3-only",
       "Batch 5: < 1 warns and clamps to 1; non-numeric warns and falls back to 90"),
    _c("QWEN3_DEFAULT_CONTEXT", "''", "", "unset-like", "preserved", "qwen3-only"),
    # External ASR backend
    _c("EXTERNAL_ASR_BASE_URL", "''", "", "not-applicable", "preserved", "external-only"),
    _c("EXTERNAL_ASR_API_KEY", "''", "", "not-applicable", "preserved", "external-only"),
    _c("EXTERNAL_ASR_MODEL", "''", "", "not-applicable", "preserved", "external-only"),
    _c("EXTERNAL_ASR_MODE", "transcriptions", "", "unset-like", "enum-fallback", "external-only",
       "Batch 4: unknown mode warns and falls back to transcriptions; value lowercased"),
    _c("EXTERNAL_ASR_CHUNK_SECONDS", "300", "300", "clamp-min", "fallback-default",
       "external-only",
       "Batch 5: < 1 warns and clamps to 1; non-numeric falls back to 300. "
       "Batch 4: a non-300 value warns outside chat mode (chunking is chat-only)"),
    _c("EXTERNAL_ASR_TIMEOUT_SECONDS", "600", "600", "clamp-min", "fallback-default",
       "external-only", "Batch 5: < 1 warns and clamps to 1; non-numeric falls back to 600"),
    _c("EXTERNAL_ASR_ALIGNER", "auto", "", "unset-like", "preserved", "external-only",
       "lowercased; only 'qwen' forces the Qwen aligner downstream"),
    # Serve mode and the simple-mode queue
    _c("SERVE_MODE", "simple", "simple", "not-applicable", "enum-fallback", "entrypoint",
       "entrypoint.sh: 'ray' -> Ray, anything else -> simple; Batch 4 warns on a "
       "set value that is neither simple nor ray. app.main keeps the raw value"),
    _c("GPU_CONCURRENCY", "1", "1", "clamp-min", "fallback-default", "simple",
       "Batch 5: < 1 warns and clamps to 1"),
    _c("MAX_QUEUE_SIZE", "32", "32", "preserved", "fallback-default", "simple",
       "reported in /queue-metrics only; this contract asserts no enforcement"),
    # Ray mode (declaration-level only in the tests below: the stand-ins
    # provide no ray.serve, so app.serve_deployments cannot be imported)
    _c("PIPELINE_STRATEGY", "replicate", "replicate", "unset-like", "enum-fallback", "ray-only",
       "Batch 4: empty/unknown warns and normalizes to replicate; declaration-level"),
    _c("RAY_DASHBOARD_HOST", "127.0.0.1 (entrypoint)", "127.0.0.1", "unset-like", "preserved",
       "entrypoint-ray", "entrypoint.sh ${RAY_DASHBOARD_HOST:-127.0.0.1}; declaration-level"),
    _c("RAY_DASHBOARD_PORT", "n/a (Compose port mapping)", None, "not-applicable", "preserved",
       "compose-only",
       "host-side published port, default 8265 in the ports mapping; "
       "not a container environment entry; TEMPLATE_ONLY"),
    _c("WHISPER_BATCH_SIZE", "4", "4", "clamp-min", "fallback-default", "ray-split",
       "Batch 5: declaration-level"),
    _c("ALIGN_BATCH_SIZE", "8", "8", "clamp-min", "fallback-default", "ray-split",
       "Batch 5: declaration-level"),
    _c("DIARIZE_BATCH_SIZE", "2", "2", "clamp-min", "fallback-default", "ray-split",
       "Batch 5: declaration-level"),
    _c("BATCH_WAIT_TIMEOUT", "0.0", "0", "preserved", "fallback-default", "ray",
       "0 = run at once (the intended zero); Batch 5: negatives clamp to 0, "
       "non-numeric falls back to 0.0; declaration-level"),
    _c("DIARIZE_BATCH_WAIT_TIMEOUT", "BATCH_WAIT_TIMEOUT", "", "preserved", "fallback-default",
       "ray", "Batch 5: unset/empty/non-numeric -> BATCH_WAIT_TIMEOUT; an explicit 0 "
       "is kept; declaration-level"),
    _c("WHISPER_GPU_FRACTION", "0.5", "0.5", "fallback-default", "fallback-default", "ray-split",
       "Batch 5: outside (0, 1] warns and falls back to the default, not clamped; "
       "declaration-level"),
    _c("ALIGN_GPU_FRACTION", "0.3", "0.3", "fallback-default", "fallback-default", "ray-split",
       "Batch 5: outside (0, 1] falls back to 0.3; declaration-level"),
    _c("DIARIZE_GPU_FRACTION", "0.2", "0.2", "fallback-default", "fallback-default", "ray-split",
       "Batch 5: outside (0, 1] falls back to 0.2; declaration-level"),
    _c("STAGE_MAX_ONGOING_REQUESTS", "2", "2", "clamp-min", "fallback-default", "ray-split",
       "pre-existing max(1, ...) clamp; declaration-level"),
    _c("PIPELINE_MAX_ONGOING_REQUESTS", "5", "5", "clamp-min", "fallback-default",
       "ray-replicate", "pre-existing max(1, ...) clamp; declaration-level"),
    _c("NUM_GPU_REPLICAS", "1", "1", "clamp-min", "fallback-default", "ray",
       "Batch 5: parsed once in serve_deployments; ray_settings._replicas agrees; "
       "declaration-level for the deployment constants"),
    _c("WHISPER_NUM_REPLICAS", "NUM_GPU_REPLICAS", "", "clamp-min", "fallback-default",
       "ray-split", "Batch 5: unset/empty/invalid -> NUM_GPU_REPLICAS; declaration-level "
       "for serve_deployments, probed via ray_settings._replicas"),
    _c("ALIGN_NUM_REPLICAS", "NUM_GPU_REPLICAS", "", "clamp-min", "fallback-default",
       "ray-split", "Batch 5: falls back to NUM_GPU_REPLICAS; declaration-level/probed "
       "as WHISPER_NUM_REPLICAS"),
    _c("DIARIZE_NUM_REPLICAS", "NUM_GPU_REPLICAS", "", "clamp-min", "fallback-default",
       "ray-split", "Batch 5: falls back to NUM_GPU_REPLICAS; declaration-level/probed "
       "as WHISPER_NUM_REPLICAS"),
    _c("RAY_OBJECT_STORE_MEMORY", "4000000000 (entrypoint)", "4000000000", "preserved",
       "unvalidated-ray", "entrypoint-ray",
       "entrypoint ray branch parses int(float(...)) with no tolerance; "
       "declaration-level"),
    _c("RAY_TMPDIR", "/ray-tmp (entrypoint)", "/ray-tmp", "unset-like", "preserved",
       "entrypoint-ray", "entrypoint default; app.serve_app falls back to '' if unset; "
       "declaration-level"),
    _c("RAY_SPILL_DIR", "/.cache/ray-spill (entrypoint)", "/.cache/ray-spill", "unset-like",
       "preserved", "entrypoint-ray", "entrypoint default; declaration-level"),
    _c("RAY_ROTATION_MAX_BYTES", "10485760 (entrypoint)", "10485760", "unset-like", "preserved",
       "entrypoint-ray", "exported by entrypoint.sh for the Ray libraries; declaration-level"),
    _c("RAY_ROTATION_BACKUP_COUNT", "1 (entrypoint)", "1", "unset-like", "preserved",
       "entrypoint-ray", "exported by entrypoint.sh for the Ray libraries; declaration-level"),
    _c("RAY_PLASMA_DIR", "/dev/shm (entrypoint)", None, "unset-like", "preserved",
       "entrypoint-ray",
       "TEMPLATE_ONLY/NOT_FORWARDED: not in the Compose environment list; "
       "entrypoint defaults it to /dev/shm; declaration-level"),
]

BY_NAME = {entry.name: entry for entry in CONTRACT}

ZERO_TOKENS = {"off-at-zero", "clamp-min", "fallback-default", "preserved",
               "unset-like", "not-applicable", "library"}
INVALID_TOKENS = {"fallback-default", "preserved", "enum-fallback", "not-applicable",
                  "library", "flag-on-list", "flag-off-list", "unvalidated-ray"}


def _empty_env_file(tmp_path):
    path = tmp_path / "empty.env"
    path.write_text("", encoding="utf-8")
    return str(path)


def _compose(compose_file, tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return parse_compose_environment(
        compose_file=compose_file, env_file=str(path))


def _probe_contract(overrides):
    """probe_contract_settings.py in a fresh interpreter, Batch 5 pattern."""
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR")
           if k in os.environ}
    env.update(overrides)
    env["PYTHONPATH"] = os.pathsep.join([STUBS, APP_ROOT])
    proc = subprocess.run(
        [sys.executable, os.path.join(HERE, "probe_contract_settings.py")],
        capture_output=True, text=True, env=env, cwd=APP_ROOT, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    for section, entry in report.items():
        assert "import_error" not in entry, f"{section}: {entry}"
    return report, proc.stderr


# ---------------------------------------------------------------------------
# Matrix completeness and the Compose layer
# ---------------------------------------------------------------------------
def test_matrix_covers_every_declared_setting():
    declared = set(forwarding.template_settings())
    declared |= forwarding.settings_read_by_the_code()
    for compose_file in COMPOSE_FILES:
        with open(compose_file, encoding="utf-8") as handle:
            declared |= set(COMPOSE_ENV_LINE.findall(handle.read()))
    exempt = set(forwarding.NOT_FORWARDED) | set(forwarding.TEMPLATE_ONLY)
    assert len(BY_NAME) == len(CONTRACT), "duplicate names in the matrix"
    missing = sorted(declared - set(BY_NAME) - exempt)
    assert not missing, (
        f"declared settings with no contract entry: {missing}; "
        "add a matrix row or an exemption with its reason upstream")
    stale = sorted(set(BY_NAME) - declared - exempt)
    assert not stale, f"matrix rows for settings nothing declares: {stale}"


def test_every_entry_uses_the_controlled_vocabulary():
    for entry in CONTRACT:
        assert entry.app_default, entry.name
        assert entry.scope, entry.name
        assert entry.zero in ZERO_TOKENS, entry
        assert entry.invalid in INVALID_TOKENS, entry


@pytest.mark.parametrize("compose_file", COMPOSE_FILES)
def test_compose_defaults_match_the_matrix(compose_file, tmp_path):
    """With nothing set on the host, each container value is the matrix's
    Compose default ('' for the postponed-to-code pass-throughs)."""
    container = parse_compose_environment(
        compose_file=compose_file, env_file=_empty_env_file(tmp_path))
    for entry in CONTRACT:
        if entry.compose_default is None:
            assert entry.name not in container, (
                f"{entry.name} is recorded as not forwarded but Compose sets it "
                f"to {container.get(entry.name)!r}")
        else:
            assert container.get(entry.name) == entry.compose_default, (
                f"{entry.name}: Compose gives {container.get(entry.name)!r}, "
                f"the matrix records {entry.compose_default!r}")


# The load-bearing zero/invalid rules, spot-checked against the matrix
# rows themselves; the probe tests below prove the runtime half.
KEY_ZERO = {
    "GPU_CONCURRENCY": "clamp-min",
    "QWEN3_CHUNK_SECONDS": "clamp-min",
    "EXTERNAL_ASR_CHUNK_SECONDS": "clamp-min",
    "EXTERNAL_ASR_TIMEOUT_SECONDS": "clamp-min",
    "HEALTH_STAGE_TIMEOUT_SECONDS": "fallback-default",
    "HEALTH_MIN_SHM_FREE_PCT": "off-at-zero",
    "HEALTH_MIN_DISK_FREE_MB": "off-at-zero",
    "MAX_AUDIO_SECONDS": "off-at-zero",
    "MAX_INFLIGHT_AUDIO_SECONDS": "off-at-zero",
    "MAX_QUEUED_REQUESTS": "off-at-zero",
    "QUEUE_WAIT_TIMEOUT_SECONDS": "off-at-zero",
    "MAX_ASYNC_JOBS": "off-at-zero",
    "MODEL_KEEP_ALIVE_SECONDS": "off-at-zero",
    "MAX_LOADED_MODELS": "off-at-zero",
    "MAX_FILE_SIZE_MB": "off-at-zero",
    "JOB_TTL_SECONDS": "clamp-min",
    "JOB_RESULT_TTL_SECONDS": "clamp-min",
    "MODEL_EVICTION_INTERVAL_SECONDS": "clamp-min",
    "BATCH_WAIT_TIMEOUT": "preserved",
    "DIARIZE_BATCH_WAIT_TIMEOUT": "preserved",
    "WHISPER_GPU_FRACTION": "fallback-default",
    "ALIGN_GPU_FRACTION": "fallback-default",
    "DIARIZE_GPU_FRACTION": "fallback-default",
    "NUM_GPU_REPLICAS": "clamp-min",
    "WHISPER_BATCH_SIZE": "clamp-min",
    "DEVICE": "unset-like",
    "COMPUTE_TYPE": "unset-like",
    "BATCH_SIZE": "preserved",
    "LOG_LEVEL": "fallback-default",
}
KEY_INVALID = {
    "GPU_CONCURRENCY": "fallback-default",
    "QWEN3_CHUNK_SECONDS": "fallback-default",
    "EXTERNAL_ASR_CHUNK_SECONDS": "fallback-default",
    "EXTERNAL_ASR_TIMEOUT_SECONDS": "fallback-default",
    "HEALTH_STAGE_TIMEOUT_SECONDS": "fallback-default",
    "ASR_BACKEND": "enum-fallback",
    "EXTERNAL_ASR_MODE": "enum-fallback",
    "PIPELINE_STRATEGY": "enum-fallback",
    "DIARIZE_ON_ERROR": "enum-fallback",
    "VAD_METHOD": "enum-fallback",
    "VAD_ONSET": "fallback-default",
    "WHISPER_GPU_FRACTION": "fallback-default",
    "WHISPER_BATCH_SIZE": "fallback-default",
    "BATCH_WAIT_TIMEOUT": "fallback-default",
    "DIARIZE_BATCH_WAIT_TIMEOUT": "fallback-default",
    "NUM_GPU_REPLICAS": "fallback-default",
    "JOB_RESULT_TTL_SECONDS": "fallback-default",
    "LOG_LEVEL": "fallback-default",
    "MAX_FILE_SIZE_MB": "fallback-default",
    "MAX_AUDIO_SECONDS": "fallback-default",
}


def test_key_zero_and_invalid_semantics_are_recorded():
    for name, expected in KEY_ZERO.items():
        assert BY_NAME[name].zero == expected, name
    for name, expected in KEY_INVALID.items():
        assert BY_NAME[name].invalid == expected, name


@pytest.mark.parametrize("compose_file", COMPOSE_FILES)
def test_compose_host_interactions_behind_the_matrix(compose_file, tmp_path):
    """The host-side half of Batches 1 and 6 that a single default per
    variable cannot express: the TTL pass-through, HF_HOME following
    CACHE_DIR only when the host leaves it unset, and the two
    host-overridable library variables."""
    # Batch 1: only JOB_TTL_SECONDS set -> the result TTL stays empty in
    # the container, so the application default follows JOB_TTL_SECONDS.
    container = _compose(compose_file, tmp_path, "ttl.env",
                         "JOB_TTL_SECONDS=172800\n")
    assert container["JOB_TTL_SECONDS"] == "172800"
    assert container["JOB_RESULT_TTL_SECONDS"] == ""
    container = _compose(compose_file, tmp_path, "ttl-explicit.env",
                         "JOB_TTL_SECONDS=172800\nJOB_RESULT_TTL_SECONDS=7200\n")
    assert container["JOB_RESULT_TTL_SECONDS"] == "7200"

    # Batch 6: HF_HOME prefers the host, then CACHE_DIR.
    container = _compose(compose_file, tmp_path, "cache.env",
                         "CACHE_DIR=/custom-cache\n")
    assert container["HF_HOME"] == "/custom-cache"
    assert container["NLTK_DATA"] == "/.cache/nltk_data"
    assert container["PYTHONWARNINGS"] == "ignore::UserWarning"
    container = _compose(
        compose_file, tmp_path, "host.env",
        "HF_HOME=/host-hf\nCACHE_DIR=/custom-cache\n"
        "PYTHONWARNINGS=error::UserWarning\nNLTK_DATA=/host-nltk\n"
        "DEVICE=cpu\nCOMPUTE_TYPE=int8\nBATCH_SIZE=2\n")
    assert container["HF_HOME"] == "/host-hf"
    assert container["PYTHONWARNINGS"] == "error::UserWarning"
    assert container["NLTK_DATA"] == "/host-nltk"
    assert container["DEVICE"] == "cpu"
    assert container["COMPUTE_TYPE"] == "int8"
    assert container["BATCH_SIZE"] == "2"


# ---------------------------------------------------------------------------
# Runtime probes: application-layer defaults and changed semantics
# ---------------------------------------------------------------------------
def test_app_layer_defaults_when_unset():
    """The stand-in torch reports no CUDA, so detection resolves cpu."""
    report, _ = _probe_contract({})
    p = report["pipeline"]
    assert p["device"] == "cpu"
    assert p["compute_type"] == "int8"
    assert p["batch_size"] == 2
    assert p["align_device"] == "cpu"
    assert p["cache_dir"] == "/.cache"
    assert p["preload_model"] is None
    assert p["default_model"] == "large-v3"
    assert p["asr_backend"] == "whisper"
    assert p["diarize_on_error"] == "flag"
    assert p["max_loaded_models"] == 0
    assert p["model_keep_alive_seconds"] == 0
    assert p["model_eviction_interval_seconds"] == 60
    assert p["clear_gpu_after_transcribe"] is True
    assert p["diarize_clustering_threshold"] is None
    assert p["diarize_min_duration_off"] is None
    assert p["diarize_param_overrides"] is None
    assert p["diarize_fill_nearest"] is False
    assert p["vad_method"] is None
    assert p["vad_onset"] is None
    assert p["vad_offset"] is None
    assert p["resegment_by_speaker"] is False

    assert report["main"] == {"max_file_size_mb": 1000, "serve_mode": "simple"}
    assert report["health"] == {
        "health_min_shm_free_pct": 5.0,
        "health_min_disk_free_mb": 500.0,
        "health_stage_timeout_seconds": 5.0,
    }
    assert report["admission"] == {
        "max_audio_seconds": 0, "max_inflight_audio_seconds": 0,
        "max_queued_audio_seconds": 0, "max_queued_requests": 0,
        "queue_wait_timeout_seconds": 0}
    jobs = report["jobs"]
    assert jobs["job_ttl_seconds"] == 86400
    assert jobs["job_result_ttl_seconds"] == 86400
    assert jobs["max_async_jobs"] == 16
    assert jobs["async_jobs_enabled"] is True
    assert jobs["jobs_list_enabled"] is False
    assert jobs["job_dir"].endswith("whisperx-jobs")

    assert report["queue"] == {"gpu_concurrency": 1, "max_queue_size": 32}
    assert report["external"] == {
        "mode": "transcriptions", "chunk_seconds": 300,
        "timeout_seconds": 600, "aligner": "auto"}
    qwen = report["qwen3"]
    assert qwen["chunk_seconds"] == 90
    assert qwen["device"] == "cpu"
    assert qwen["asr_model_id"] == "Qwen/Qwen3-ASR-1.7B-hf"
    assert qwen["aligner_model_id"] == "Qwen/Qwen3-ForcedAligner-0.6B-hf"
    assert qwen["default_context"] == ""

    dog = report["watchdog"]
    assert dog["enabled"] is True
    assert dog["interval"] == 30
    assert dog["timeout"] == 10
    assert dog["failures"] == 6
    assert dog["shm_max_used"] == 98
    assert dog["shm_failures"] == 4
    assert dog["stop_timeout"] == 30
    assert dog["url"] == "http://127.0.0.1:9000/health"
    assert dog["shm_path"] == "/dev/shm"

    assert report["ray_settings"] == {
        "NUM_GPU_REPLICAS": 1, "WHISPER_NUM_REPLICAS": 1,
        "ALIGN_NUM_REPLICAS": 1, "DIARIZE_NUM_REPLICAS": 1}
    logging_report = report["logging"]
    assert logging_report["env_resolve"] == 20
    assert logging_report["env_setup"] == 20
    assert logging_report["arg_debug"] == 10
    assert logging_report["arg_warn"] == 30
    assert logging_report["arg_empty"] == 20


def test_zero_values_clamp_or_fall_back_where_the_matrix_says_so():
    report, stderr = _probe_contract({
        "GPU_CONCURRENCY": "0",
        "QWEN3_CHUNK_SECONDS": "0",
        "EXTERNAL_ASR_CHUNK_SECONDS": "0",
        "EXTERNAL_ASR_TIMEOUT_SECONDS": "0",
        "HEALTH_STAGE_TIMEOUT_SECONDS": "0",
        "MODEL_EVICTION_INTERVAL_SECONDS": "0",
        "MAX_ASYNC_JOBS": "0",
        "WATCHDOG_INTERVAL_SECONDS": "0",
        "WATCHDOG_FAILURES": "0",
        "WATCHDOG_STOP_TIMEOUT_SECONDS": "0",
        "JOB_TTL_SECONDS": "0",
        "JOB_DIR": "/custom-jobs-contract",
        "MAX_FILE_SIZE_MB": "0",
    })
    assert report["queue"]["gpu_concurrency"] == 1
    assert report["qwen3"]["chunk_seconds"] == 1
    assert report["external"]["chunk_seconds"] == 1
    assert report["external"]["timeout_seconds"] == 1
    assert report["health"]["health_stage_timeout_seconds"] == 5.0
    assert report["pipeline"]["model_eviction_interval_seconds"] == 30
    # Off-at-zero stays 0: it is a documented disable, not a clamp.
    assert report["jobs"]["max_async_jobs"] == 0
    assert report["main"]["max_file_size_mb"] == 0
    assert report["watchdog"]["interval"] == 0.1
    assert report["watchdog"]["failures"] == 1
    assert report["watchdog"]["stop_timeout"] == 1.0
    # JOB_TTL_SECONDS floors at 60, and the unset result TTL follows it.
    assert report["jobs"]["job_ttl_seconds"] == 60
    assert report["jobs"]["job_result_ttl_seconds"] == 60
    assert report["jobs"]["job_dir"] == "/custom-jobs-contract"
    for name in ("GPU_CONCURRENCY", "QWEN3_CHUNK_SECONDS",
                 "EXTERNAL_ASR_CHUNK_SECONDS", "EXTERNAL_ASR_TIMEOUT_SECONDS",
                 "HEALTH_STAGE_TIMEOUT_SECONDS"):
        assert name in stderr, stderr


def test_non_numeric_values_fall_back_to_the_matrix_defaults():
    report, stderr = _probe_contract({
        "GPU_CONCURRENCY": "abc",
        "QWEN3_CHUNK_SECONDS": "abc",
        "EXTERNAL_ASR_CHUNK_SECONDS": "abc",
        "EXTERNAL_ASR_TIMEOUT_SECONDS": "abc",
        "HEALTH_STAGE_TIMEOUT_SECONDS": "abc",
        "HEALTH_MIN_SHM_FREE_PCT": "abc",
        "BATCH_SIZE": "abc",
        "MAX_LOADED_MODELS": "abc",
        "MODEL_KEEP_ALIVE_SECONDS": "abc",
        "MODEL_EVICTION_INTERVAL_SECONDS": "abc",
        "JOB_TTL_SECONDS": "abc",
        "JOB_RESULT_TTL_SECONDS": "abc",
        "MAX_ASYNC_JOBS": "abc",
        "MAX_FILE_SIZE_MB": "abc",
        "MAX_AUDIO_SECONDS": "abc",
        "WATCHDOG_INTERVAL_SECONDS": "abc",
    })
    assert report["queue"]["gpu_concurrency"] == 1
    assert report["qwen3"]["chunk_seconds"] == 90
    assert report["external"]["chunk_seconds"] == 300
    assert report["external"]["timeout_seconds"] == 600
    assert report["health"]["health_stage_timeout_seconds"] == 5.0
    assert report["health"]["health_min_shm_free_pct"] == 5.0
    assert report["pipeline"]["batch_size"] == 2
    assert report["pipeline"]["max_loaded_models"] == 0
    assert report["pipeline"]["model_keep_alive_seconds"] == 0
    assert report["pipeline"]["model_eviction_interval_seconds"] == 60
    assert report["jobs"]["job_ttl_seconds"] == 86400
    assert report["jobs"]["job_result_ttl_seconds"] == 86400
    assert report["jobs"]["max_async_jobs"] == 16
    assert report["main"]["max_file_size_mb"] == 1000
    assert report["admission"]["max_audio_seconds"] == 0
    assert report["watchdog"]["interval"] == 30
    for name in ("GPU_CONCURRENCY", "QWEN3_CHUNK_SECONDS",
                 "EXTERNAL_ASR_CHUNK_SECONDS", "EXTERNAL_ASR_TIMEOUT_SECONDS",
                 "HEALTH_STAGE_TIMEOUT_SECONDS", "BATCH_SIZE"):
        assert name in stderr, stderr


def test_empty_device_settings_resolve_by_detection():
    """Batch 6 post-fix semantics: Compose forwards '' for unset device
    settings; '' and whitespace follow detection (cpu on the stand-ins),
    and an explicit DEVICE drives COMPUTE_TYPE and BATCH_SIZE."""
    report, _ = _probe_contract({
        "DEVICE": "", "COMPUTE_TYPE": "   ", "BATCH_SIZE": "", "ALIGN_DEVICE": ""})
    p = report["pipeline"]
    assert p["device"] == "cpu"
    assert p["compute_type"] == "int8"
    assert p["batch_size"] == 2
    assert p["align_device"] == "cpu"
    assert report["qwen3"]["device"] == "cpu"

    report, _ = _probe_contract({
        "DEVICE": "cuda", "COMPUTE_TYPE": "", "BATCH_SIZE": ""})
    p = report["pipeline"]
    assert p["device"] == "cuda"
    assert p["compute_type"] == "float16"
    assert p["batch_size"] == 16
    assert p["align_device"] == "cuda"
    assert report["qwen3"]["device"] == "cuda"


def test_job_result_ttl_follows_job_ttl_unless_set():
    """Batch 1 at the application layer: an empty JOB_RESULT_TTL_SECONDS
    (the Compose pass-through) defaults to JOB_TTL_SECONDS."""
    report, _ = _probe_contract({
        "JOB_TTL_SECONDS": "172800", "JOB_RESULT_TTL_SECONDS": ""})
    assert report["jobs"]["job_ttl_seconds"] == 172800
    assert report["jobs"]["job_result_ttl_seconds"] == 172800

    report, _ = _probe_contract({
        "JOB_TTL_SECONDS": "172800", "JOB_RESULT_TTL_SECONDS": "7200"})
    assert report["jobs"]["job_ttl_seconds"] == 172800
    assert report["jobs"]["job_result_ttl_seconds"] == 7200


def test_enum_fallbacks_warn_and_valid_values_pass_through():
    report, stderr = _probe_contract({
        "ASR_BACKEND": "bogus",
        "EXTERNAL_ASR_MODE": "bogus",
        "DIARIZE_ON_ERROR": "bogus",
        "VAD_METHOD": "bogus",
        "VAD_ONSET": "0",
        "EXTERNAL_ASR_ALIGNER": "QWEN",
        "SERVE_MODE": "bogus",
    })
    assert report["pipeline"]["asr_backend"] == "whisper"
    assert report["external"]["mode"] == "transcriptions"
    assert report["pipeline"]["diarize_on_error"] == "flag"
    assert report["pipeline"]["vad_method"] is None
    assert report["pipeline"]["vad_onset"] is None
    assert report["external"]["aligner"] == "qwen"
    # app.main keeps the raw value; entrypoint.sh owns the simple-mode
    # fallback and its Batch 4 warning (asserted at declaration level).
    assert report["main"]["serve_mode"] == "bogus"
    assert "ASR_BACKEND" in stderr, stderr
    assert "EXTERNAL_ASR_MODE" in stderr, stderr

    report, _ = _probe_contract({
        "ASR_BACKEND": "qwen3",
        "EXTERNAL_ASR_MODE": "chat",
        "DIARIZE_ON_ERROR": "fail",
        "SERVE_MODE": "ray",
    })
    assert report["pipeline"]["asr_backend"] == "qwen3"
    assert report["external"]["mode"] == "chat"
    assert report["pipeline"]["diarize_on_error"] == "fail"
    assert report["main"]["serve_mode"] == "ray"


def test_queued_bounds_warn_only_while_inflight_is_zero():
    report, stderr = _probe_contract({
        "MAX_INFLIGHT_AUDIO_SECONDS": "0",
        "MAX_QUEUED_REQUESTS": "5",
        "QUEUE_WAIT_TIMEOUT_SECONDS": "10",
    })
    assert report["admission"]["max_inflight_audio_seconds"] == 0
    assert report["admission"]["max_queued_requests"] == 5
    assert "have no effect while" in stderr, stderr

    report, stderr = _probe_contract({
        "MAX_INFLIGHT_AUDIO_SECONDS": "100",
        "MAX_QUEUED_REQUESTS": "5",
    })
    assert report["admission"]["max_inflight_audio_seconds"] == 100
    assert "have no effect while" not in stderr, stderr


def test_external_chunk_warns_only_outside_chat_mode():
    report, stderr = _probe_contract({
        "EXTERNAL_ASR_MODE": "transcriptions",
        "EXTERNAL_ASR_CHUNK_SECONDS": "60",
    })
    assert report["external"]["chunk_seconds"] == 60
    assert "chunking applies only in chat mode" in stderr, stderr

    report, stderr = _probe_contract({
        "EXTERNAL_ASR_MODE": "chat",
        "EXTERNAL_ASR_CHUNK_SECONDS": "60",
    })
    assert report["external"]["mode"] == "chat"
    assert "chunking applies only in chat mode" not in stderr, stderr


def test_log_level_empty_and_invalid_fall_back_to_info():
    report, _ = _probe_contract({"LOG_LEVEL": ""})
    assert report["logging"]["env_resolve"] == 20
    assert report["logging"]["env_setup"] == 20

    report, stderr = _probe_contract({"LOG_LEVEL": "bogus"})
    resolve = report["logging"]["env_resolve"]
    assert isinstance(resolve, dict) and resolve["error"].startswith("ValueError"), resolve
    assert report["logging"]["env_setup"] == 20
    assert "Invalid LOG_LEVEL" in stderr, stderr


def test_ray_settings_replica_fallbacks():
    """ray_settings._replicas (the num_cpus path, no Ray import): an
    invalid per-stage value falls through to NUM_GPU_REPLICAS, an
    explicit 0 clamps to 1 immediately, empty falls through."""
    report, _ = _probe_contract({
        "NUM_GPU_REPLICAS": "3",
        "WHISPER_NUM_REPLICAS": "abc",
        "ALIGN_NUM_REPLICAS": "0",
        "DIARIZE_NUM_REPLICAS": "",
    })
    assert report["ray_settings"] == {
        "NUM_GPU_REPLICAS": 3,
        "WHISPER_NUM_REPLICAS": 3,
        "ALIGN_NUM_REPLICAS": 1,
        "DIARIZE_NUM_REPLICAS": 3,
    }


# ---------------------------------------------------------------------------
# Declaration-level assertions for what cannot be imported in CI
# ---------------------------------------------------------------------------
def test_ray_only_settings_match_their_declaration_level_rows():
    """app.serve_deployments imports ray.serve, which the stand-in
    packages do not provide, so these constants cannot be probed in a
    subprocess (the reason Batch 5 records). Assert the source-level
    declarations the matrix rows state, no more."""
    with open(os.path.join(REPO_ROOT, "app", "serve_deployments.py"),
              encoding="utf-8") as handle:
        source = handle.read()

    # Batch 5 tolerant helpers: clamps and fallbacks per the matrix.
    assert '_env_int_at_least("WHISPER_BATCH_SIZE", 4, 1)' in source
    assert '_env_int_at_least("ALIGN_BATCH_SIZE", 8, 1)' in source
    assert '_env_int_at_least("DIARIZE_BATCH_SIZE", 2, 1)' in source
    assert '_env_float_at_least("BATCH_WAIT_TIMEOUT", 0.0, 0.0)' in source
    assert '"DIARIZE_BATCH_WAIT_TIMEOUT", BATCH_WAIT_TIMEOUT' in source
    assert '_env_int_at_least("NUM_GPU_REPLICAS", 1, 1)' in source
    assert '_env_int_at_least("WHISPER_NUM_REPLICAS", NUM_GPU_REPLICAS, 1)' in source
    assert '_env_int_at_least("ALIGN_NUM_REPLICAS", NUM_GPU_REPLICAS, 1)' in source
    assert '_env_int_at_least("DIARIZE_NUM_REPLICAS", NUM_GPU_REPLICAS, 1)' in source
    assert '_env_gpu_fraction("WHISPER_GPU_FRACTION", 0.5)' in source
    assert '_env_gpu_fraction("ALIGN_GPU_FRACTION", 0.3)' in source
    assert '_env_gpu_fraction("DIARIZE_GPU_FRACTION", 0.2)' in source
    assert '"num_gpus": WHISPER_GPU_FRACTION' in source
    assert '"num_gpus": ALIGN_GPU_FRACTION' in source
    assert '"num_gpus": DIARIZE_GPU_FRACTION' in source
    assert 'int(os.getenv(' not in source
    assert 'float(os.getenv(' not in source

    # Pre-existing ongoing-request clamps.
    assert 'max(1, _env_int("STAGE_MAX_ONGOING_REQUESTS", 2))' in source
    assert 'max(1, _env_int("PIPELINE_MAX_ONGOING_REQUESTS", 5))' in source

    # Batch 4 strategy validation (empty -> replicate, unknown -> replicate).
    assert 'PIPELINE_STRATEGY = os.getenv("PIPELINE_STRATEGY") or "replicate"' in source
    assert 'if PIPELINE_STRATEGY not in ("split", "replicate"):' in source

    # Batch 6 second half: the resolved pipeline DEVICE, not a raw
    # getenv, decides the full-pipeline GPU request.
    assert "    DEVICE,\n" in source
    assert '_FULL_PIPELINE_GPUS = 0.0 if DEVICE.lower() == "cpu" else 1.0' in source


def test_entrypoint_defaults_match_their_matrix_rows():
    """entrypoint.sh runs no unit-testable import; assert the shell
    declarations the matrix rows state (Ray defaults and the Batch 4
    SERVE_MODE warning that falls back to simple mode)."""
    with open(os.path.join(REPO_ROOT, "entrypoint.sh"),
              encoding="utf-8") as handle:
        source = handle.read()

    assert "is not simple or ray; falling back to simple" in source
    assert 'RAY_OBJECT_STORE_MEMORY="${RAY_OBJECT_STORE_MEMORY:-4000000000}"' in source
    assert 'RAY_PLASMA_DIR="${RAY_PLASMA_DIR:-/dev/shm}"' in source
    assert 'RAY_TMPDIR="${RAY_TMPDIR:-/ray-tmp}"' in source
    assert 'RAY_SPILL_DIR="${RAY_SPILL_DIR:-/.cache/ray-spill}"' in source
    assert 'RAY_ROTATION_MAX_BYTES="${RAY_ROTATION_MAX_BYTES:-10485760}"' in source
    assert 'RAY_ROTATION_BACKUP_COUNT="${RAY_ROTATION_BACKUP_COUNT:-1}"' in source
    assert 'RAY_DASHBOARD_HOST="${RAY_DASHBOARD_HOST:-127.0.0.1}"' in source
