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
    "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "HF_HOME", "HOME", "PATH",
    "TRANSFORMERS_CACHE", "XDG_CACHE_HOME", "TORCH_HOME", "NUMBA_CACHE_DIR",
    "PYTHONPATH", "LD_LIBRARY_PATH", "RAY_ADDRESS",
    # set by entrypoint.sh (default /dev/shm) and passed to Ray as the
    # object store directory; not a documented user setting
    "RAY_PLASMA_DIR",
}

READER = re.compile(
    r'(?:getenv|environ\.get|_env_int|_env_flag|_env_float)\(\s*["\']([A-Z_][A-Z0-9_]*)["\']'
)


def settings_read_by_the_code():
    found = set()
    for path in sorted((ROOT / "app").rglob("*.py")):
        found.update(READER.findall(path.read_text()))
        found.update(re.findall(r'environ\[\s*["\']([A-Z_][A-Z0-9_]*)["\']',
                                path.read_text()))
    return found - NOT_FORWARDED


@pytest.mark.parametrize("compose_file", COMPOSE_FILES)
def test_every_setting_the_code_reads_is_forwarded(compose_file):
    text = (ROOT / compose_file).read_text()
    missing = sorted(name for name in settings_read_by_the_code()
                     if not re.search(rf"^\s*-\s*{name}=", text, re.M))
    assert not missing, (
        f"{compose_file} does not forward {missing}; a value for it in the "
        "user's .env would reach no container"
    )


def test_the_batch_wait_defaults_to_zero_everywhere():
    """A group of requests at a stage is run one request at a time, so waiting
    to collect a group only delays the request that is already there.

    `app/serve_deployments.py` imports ray, which the stand-in packages do not
    provide, so the default is read from the source instead of imported.
    """
    source = (ROOT / "app/serve_deployments.py").read_text()
    assert 'os.getenv("BATCH_WAIT_TIMEOUT", "0")' in source
    assert 'os.getenv("DIARIZE_BATCH_WAIT_TIMEOUT") or BATCH_WAIT_TIMEOUT' in source

    for compose_file in COMPOSE_FILES:
        text = (ROOT / compose_file).read_text()
        assert "BATCH_WAIT_TIMEOUT=${BATCH_WAIT_TIMEOUT:-0}" in text, compose_file

    # Configuration lines only: the changelog names 0.1 as the old value.
    for doc in ("README.md", ".env.example"):
        text = (ROOT / doc).read_text()
        stale = re.findall(r"^#?\s*BATCH_WAIT_TIMEOUT=0\.1\b", text, re.M)
        assert not stale, f"{doc} still documents 0.1 as the default"


def test_the_stages_run_one_request_at_a_time():
    """With a single worker thread per replica, a batch wait brings no gain and
    more replicas are the only way to raise concurrency. If this changes, the
    documentation and the batch-wait default need to be revisited."""
    source = (ROOT / "app/serve_deployments.py").read_text()
    assert "max_workers=1" in source
    readme = (ROOT / "README.md").read_text()
    assert "How Many Files Are Transcribed at Once" in readme
