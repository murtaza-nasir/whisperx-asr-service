"""Every setting the code reads is forwarded by both Compose files.

The Compose files pass the container environment through by name, one line per
setting. A setting that is read by the code but missing from those lists
reaches no container, and a value for it in the user's `.env` is ignored
without a warning.
"""
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
COMPOSE_FILES = ("docker-compose.yml", "docker-compose.dev.yml")

# Read by the code but deliberately not forwarded: set by the image or the
# runtime, not by the user's .env. Add a name here only with its reason.
NOT_FORWARDED = {
    # runtime and image environment
    "NVIDIA_VISIBLE_DEVICES", "HF_HOME", "HOME", "PATH",
    "TRANSFORMERS_CACHE", "XDG_CACHE_HOME", "TORCH_HOME", "NUMBA_CACHE_DIR",
    "PYTHONPATH", "LD_LIBRARY_PATH", "RAY_ADDRESS",
    # read in app/serve_deployments.py only to log it; which GPUs are
    # visible is decided by the runtime, not by a setting in .env
    "CUDA_VISIBLE_DEVICES",
    # set by entrypoint.sh (default /dev/shm) and passed to Ray as the
    # object store directory; documented in .env.example as
    # advanced/internal and not forwarded by the Compose files
    "RAY_PLASMA_DIR",
    # set by entrypoint.sh (default 3600000) for Ray's own event-stats
    # logging; an internal Ray variable, not a user setting
    "RAY_event_stats_print_interval_ms",
    # the watchdog checks this container's own /health and /dev/shm; these
    # exist for tests that run it against another address or directory and
    # are documented in .env.example as advanced/internal, not forwarded
    # by the Compose files
    "WATCHDOG_URL", "WATCHDOG_SHM_PATH",
}

# Any call whose name contains "env" with a literal setting name as its first
# argument: os.getenv and every module's own helper (_env_int, _env_flag,
# _env_float, _env, _env_or_none, _env_or_default ...). os.environ.get needs
# its own pattern because its name is split by a dot. A helper added later
# is covered without changing this test. Names may contain lowercase
# letters; setting names are conventionally uppercase but not always.
READER = re.compile(r'\b\w*env\w*\(\s*["\']([A-Za-z_][A-Za-z0-9_]*)["\']')
ENVIRON_GET = re.compile(r'\benviron\.get\(\s*["\']([A-Za-z_][A-Za-z0-9_]*)["\']')
SUBSCRIPT = re.compile(r'environ\[\s*["\']([A-Za-z_][A-Za-z0-9_]*)["\']')
# entrypoint.sh reads settings as ${NAME:-default}; a bare ${NAME} there is a
# shell variable of the script. Names may contain lowercase letters, as
# RAY_event_stats_print_interval_ms does.
SHELL_READ = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*):-')
# app/ray_settings.py passes setting names to os.getenv by value through
# _replicas(name), for example _replicas(name) for name in
# ("WHISPER_NUM_REPLICAS", ...), so those names appear only as loop
# literals, never as the literal first argument of an env call.
REPLICA_LOOP = re.compile(r'_replicas\(\w+\)\s+for\s+\w+\s+in\s*\(([^)]*)\)')
QUOTED_NAME = re.compile(r'["\']([A-Za-z_][A-Za-z0-9_]*)["\']')


def settings_read_by_the_code():
    found = set()
    for path in sorted((ROOT / "app").rglob("*.py")):
        text = path.read_text()
        found.update(READER.findall(text))
        found.update(ENVIRON_GET.findall(text))
        found.update(SUBSCRIPT.findall(text))
        for loop in REPLICA_LOOP.findall(text):
            found.update(QUOTED_NAME.findall(loop))
    found.update(SHELL_READ.findall((ROOT / "entrypoint.sh").read_text()))
    return found - NOT_FORWARDED


def test_the_reader_finds_settings_read_through_each_helper():
    """The scan is only as complete as its pattern."""
    found = settings_read_by_the_code()
    for name in ("MAX_QUEUE_SIZE",          # _env_int
                 "ASYNC_JOBS_ENABLED",      # _env_flag
                 "HEALTH_MIN_SHM_FREE_PCT", # _env_float
                 "JOB_DIR",                 # _env_or_none
                 "EXTERNAL_ASR_TIMEOUT_SECONDS",  # _env
                 "QWEN3_DEFAULT_CONTEXT",   # _env_or_default
                 "SERVE_MODE",              # entrypoint.sh
                 "WHISPER_NUM_REPLICAS",    # _replicas loop in ray_settings.py
                 "BATCH_WAIT_TIMEOUT"):     # os.getenv
        assert name in found, name

    # One name per newer pattern, checked against the source that contains
    # it: the names the environ.get and lowercase shell patterns catch are
    # exempted above, so they are absent from the filtered set.
    serve_deployments = (ROOT / "app" / "serve_deployments.py").read_text()
    assert "CUDA_VISIBLE_DEVICES" in ENVIRON_GET.findall(serve_deployments)
    entrypoint = (ROOT / "entrypoint.sh").read_text()
    assert "RAY_event_stats_print_interval_ms" in SHELL_READ.findall(entrypoint)
    ray_settings = (ROOT / "app" / "ray_settings.py").read_text()
    loop_names = {name for loop in REPLICA_LOOP.findall(ray_settings)
                  for name in QUOTED_NAME.findall(loop)}
    assert {"WHISPER_NUM_REPLICAS", "ALIGN_NUM_REPLICAS",
            "DIARIZE_NUM_REPLICAS"} <= loop_names


@pytest.mark.parametrize("compose_file", COMPOSE_FILES)
def test_every_setting_the_code_reads_is_forwarded(compose_file):
    text = (ROOT / compose_file).read_text()
    missing = sorted(name for name in settings_read_by_the_code()
                     if not re.search(rf"^\s*-\s*{name}=", text, re.M))
    assert not missing, (
        f"{compose_file} does not forward {missing}; a value for it in the "
        "user's .env would reach no container"
    )


# Names in .env.example that are not in the forwarded read set: either not
# read in app/ at all, or read but deliberately not forwarded (see
# NOT_FORWARDED). Add a name only with its reason:
# - HF_HOME: read by the Hugging Face library. With the Compose files, it is
#   set from a host HF_HOME if given, otherwise CACHE_DIR.
# - HF_HUB_OFFLINE: read by the Hugging Face library.
# - RAY_DASHBOARD_PORT: used only in the port mapping of the Compose files.
# - WATCHDOG_URL, WATCHDOG_SHM_PATH: read by app/watchdog.py, but the
#   watchdog checks this container's own /health and /dev/shm; documented
#   as advanced/internal and not forwarded by the Compose files.
# - RAY_PLASMA_DIR: read as Ray's object store directory (entrypoint.sh
#   defaults it to /dev/shm); documented as advanced/internal and not
#   forwarded by the Compose files.
TEMPLATE_ONLY = {
    "HF_HOME", "HF_HUB_OFFLINE", "RAY_DASHBOARD_PORT",
    "WATCHDOG_URL", "WATCHDOG_SHM_PATH", "RAY_PLASMA_DIR",
}


def template_settings():
    """Every setting named in .env.example, active or commented out."""
    found = set()
    for line in (ROOT / ".env.example").read_text().splitlines():
        match = re.match(r"([A-Z][A-Z0-9_]*)=", line.lstrip("# ").rstrip())
        if match:
            found.add(match.group(1))
    return found


def test_every_setting_the_code_reads_is_in_the_env_template():
    """Every setting must be documented in .env.example, which users copy to
    .env."""
    missing = sorted(settings_read_by_the_code() - template_settings())
    assert not missing, f".env.example does not document {missing}"


def test_every_template_setting_is_read_by_the_code():
    """A setting that is not read anywhere would be ignored when set in .env."""
    extra = sorted(template_settings() - settings_read_by_the_code() - TEMPLATE_ONLY)
    assert not extra, (
        f".env.example documents {extra}, which is not read anywhere; "
        "remove it or allowlist it above with its reason"
    )


def test_the_batch_wait_defaults_to_zero_everywhere():
    """A group of requests at a stage is run one request at a time, so waiting
    to collect a group only delays the request that is already there.

    `app/serve_deployments.py` imports ray, which the stand-in packages do not
    provide, so the default is read from the source instead of imported.
    """
    source = (ROOT / "app/serve_deployments.py").read_text()
    assert '_env_float_at_least("BATCH_WAIT_TIMEOUT", 0.0, 0.0)' in source
    assert '"DIARIZE_BATCH_WAIT_TIMEOUT", BATCH_WAIT_TIMEOUT' in source

    for compose_file in COMPOSE_FILES:
        text = (ROOT / compose_file).read_text()
        assert "BATCH_WAIT_TIMEOUT=${BATCH_WAIT_TIMEOUT:-0}" in text, compose_file

    # Configuration lines only.
    for doc in ("README.md", "docs/configuration.md", ".env.example"):
        text = (ROOT / doc).read_text()
        stale = re.findall(r"^#?\s*BATCH_WAIT_TIMEOUT=0\.1\b", text, re.M)
        assert not stale, f"{doc} still documents 0.1 as the default"


def test_pipeline_strategy_warns_and_falls_back_to_replicate():
    """An unknown PIPELINE_STRATEGY falls back to replicate with a warning.

    Only "split" selects the split deployments in app/serve_app.py, so any
    other value already ran the replicate deployment; it is now normalized
    to replicate so the bind and the reported value agree. Read from the
    source because app/serve_deployments.py imports ray, which the stand-in
    packages do not provide (see the batch-wait test above).
    """
    source = (ROOT / "app/serve_deployments.py").read_text()
    assert 'if PIPELINE_STRATEGY not in ("split", "replicate"):' in source
    assert "is not split or replicate; " in source
    assert 'PIPELINE_STRATEGY = "replicate"' in source


def test_the_stages_run_one_request_at_a_time():
    """With a single worker thread per replica, a batch wait brings no gain and
    more replicas are the only way to raise concurrency. If this changes, the
    documentation and the batch-wait default need to be revisited."""
    source = (ROOT / "app/serve_deployments.py").read_text()
    assert "max_workers=1" in source
    configuration = (ROOT / "docs/configuration.md").read_text()
    assert "How Many Files Are Transcribed at Once" in configuration


ASSIGNMENT = re.compile(r"[A-Z][A-Z0-9_]*=")


@pytest.mark.parametrize("doc", ["README.md", "docs/configuration.md", "SETUP_GUIDE.md", ".env.example", "DOCKERHUB.md"])
def test_configuration_examples_have_one_setting_per_line(doc):
    """In .env, everything after the first `=` is the value, so a second
    setting on the same line becomes part of the first value instead of being
    set. Shell commands with settings in front of them (`A=1 B=2 \\`) are
    not .env lines and are skipped."""
    bad = []
    for number, line in enumerate((ROOT / doc).read_text().splitlines(), 1):
        stripped = line.lstrip("# ").rstrip()
        if not re.match(r"[A-Z][A-Z0-9_]*=", stripped) or stripped.endswith("\\"):
            continue
        if len(ASSIGNMENT.findall(stripped.split(" #")[0])) > 1:
            bad.append(f"{doc}:{number}: {line.strip()}")
    assert not bad, "two settings on one line:\n" + "\n".join(bad)
