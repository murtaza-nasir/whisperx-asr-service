"""compose_env builds the container environment the way docker compose does."""

import os
import shutil
import subprocess

import pytest

from compose_env import (
    DEFAULT_COMPOSE_FILE, compose_environment, docker_compose_environment, interpolate,
    parse_compose_environment, parse_env_file,
)


def _docker_compose_available():
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "compose", "version"], capture_output=True).returncode == 0


def test_env_file_rules(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "# comment\n"
        "PLAIN=large-v3\n"
        "EMPTY=\n"
        "COMMENTED=large-v3   # Leave empty to disable\n"
        "HASH_INSIDE=a#b\n"
        'DOUBLE="  spaced  "\n'
        "SINGLE='$NOT_EXPANDED'\n"
        "export EXPORTED=yes\n"
        "\n", encoding="utf-8")
    values = parse_env_file(str(path))
    assert values == {
        "PLAIN": "large-v3", "EMPTY": "", "COMMENTED": "large-v3", "HASH_INSIDE": "a#b",
        "DOUBLE": "  spaced  ", "SINGLE": "$NOT_EXPANDED", "EXPORTED": "yes",
    }


@pytest.mark.parametrize("text, variables, expected", [
    ("${A:-x}", {}, "x"),
    ("${A:-x}", {"A": ""}, "x"),
    ("${A:-x}", {"A": "y"}, "y"),
    ("${A-x}", {"A": ""}, ""),
    ("${A-x}", {}, "x"),
    ("${A:-}", {}, ""),
    ("${A}", {}, ""),
    ("$A/b", {"A": "a"}, "a/b"),
    ("$$A", {"A": "a"}, "$A"),
    ("${A:+set}", {"A": "1"}, "set"),
    ("${A:+set}", {"A": ""}, ""),
    ("${A:-${B:-z}}", {}, "z"),
])
def test_interpolation(text, variables, expected):
    assert interpolate(text, variables) == expected


def test_a_key_missing_from_env_arrives_empty(tmp_path):
    """The mechanism behind Speakr #409."""
    path = tmp_path / ".env"
    path.write_text("HF_TOKEN=x\n", encoding="utf-8")
    env = parse_compose_environment(env_file=str(path))
    assert env["PRELOAD_MODEL"] == ""
    assert env["DEVICE"] == ""              # ${DEVICE:-}
    assert env["COMPUTE_TYPE"] == ""        # ${COMPUTE_TYPE:-}
    assert env["BATCH_SIZE"] == ""          # ${BATCH_SIZE:-}


COMPOSE_FILES = [
    DEFAULT_COMPOSE_FILE,
    os.path.join(os.path.dirname(DEFAULT_COMPOSE_FILE), "docker-compose.dev.yml"),
]


def _resolved(compose_file, tmp_path, name, contents):
    path = tmp_path / name
    path.write_text(contents, encoding="utf-8")
    return parse_compose_environment(compose_file=compose_file, env_file=str(path))


@pytest.mark.parametrize("compose_file", COMPOSE_FILES)
def test_unset_device_settings_arrive_empty_and_set_ones_pass_through(compose_file, tmp_path):
    """Device, compute type and batch size are no longer forced by Compose,
    so a host that sets nothing does not inherit defaults made for a GPU."""
    env = _resolved(compose_file, tmp_path, "unset.env", "HF_TOKEN=x\n")
    assert env["DEVICE"] == ""
    assert env["COMPUTE_TYPE"] == ""
    assert env["BATCH_SIZE"] == ""

    env = _resolved(compose_file, tmp_path, "cpu.env",
                    "DEVICE=cpu\nCOMPUTE_TYPE=int8\nBATCH_SIZE=2\n")
    assert env["DEVICE"] == "cpu"
    assert env["COMPUTE_TYPE"] == "int8"
    assert env["BATCH_SIZE"] == "2"


@pytest.mark.parametrize("compose_file", COMPOSE_FILES)
def test_hf_home_prefers_a_host_value_then_cache_dir(compose_file, tmp_path):
    env = _resolved(compose_file, tmp_path, "unset.env", "HF_TOKEN=x\n")
    assert env["HF_HOME"] == "/.cache"

    env = _resolved(compose_file, tmp_path, "cache.env", "CACHE_DIR=/custom-cache\n")
    assert env["CACHE_DIR"] == "/custom-cache"
    assert env["HF_HOME"] == "/custom-cache"

    env = _resolved(compose_file, tmp_path, "host.env",
                    "HF_HOME=/host-hf\nCACHE_DIR=/custom-cache\n")
    assert env["HF_HOME"] == "/host-hf"

    env = _resolved(compose_file, tmp_path, "empty.env",
                    "HF_HOME=\nCACHE_DIR=/custom-cache\n")
    assert env["HF_HOME"] == "/custom-cache"


@pytest.mark.parametrize("compose_file", COMPOSE_FILES)
def test_pythonwarnings_and_nltk_data_can_be_set_by_the_host(compose_file, tmp_path):
    env = _resolved(compose_file, tmp_path, "unset.env",
                    "HF_TOKEN=x\nCACHE_DIR=/custom-cache\n")
    assert env["PYTHONWARNINGS"] == "ignore::UserWarning"
    # NLTK_DATA is not tied to CACHE_DIR: the image pre-downloads its data
    # to this path, so a custom CACHE_DIR must not move it.
    assert env["NLTK_DATA"] == "/.cache/nltk_data"

    env = _resolved(compose_file, tmp_path, "host.env",
                    "PYTHONWARNINGS=error::UserWarning\nNLTK_DATA=/host-nltk\n")
    assert env["PYTHONWARNINGS"] == "error::UserWarning"
    assert env["NLTK_DATA"] == "/host-nltk"


def test_service_env_file_is_loaded_and_environment_wins(tmp_path):
    (tmp_path / ".env").write_text(
        "EXTRA=from_file\nSHARED=from_file\nREMOVED=from_file\n", encoding="utf-8")
    interp = tmp_path / "interp.env"
    interp.write_text("SHARED=from_interpolation\n", encoding="utf-8")
    compose = tmp_path / "docker-compose.yml"
    compose.write_text(
        "services:\n"
        "  whisperx-asr:\n"
        "    env_file:\n"
        "      - path: .env\n"
        "        required: false\n"
        "    environment:\n"
        "      - SHARED=${SHARED:-fallback}\n"
        "      - REMOVED\n"
        "      - ONLY=${ONLY:-x}\n", encoding="utf-8")
    env = parse_compose_environment(compose_file=str(compose), env_file=str(interp))
    assert env["EXTRA"] == "from_file"
    assert env["SHARED"] == "from_interpolation"
    assert "REMOVED" not in env
    assert env["ONLY"] == "x"


def test_missing_optional_env_file_is_ignored(tmp_path):
    interp = tmp_path / "interp.env"
    interp.write_text("DEVICE=gpu\n", encoding="utf-8")
    compose = tmp_path / "docker-compose.yml"
    compose.write_text(
        "services:\n"
        "  whisperx-asr:\n"
        "    env_file:\n"
        "      - path: .env\n"
        "        required: false\n"
        "    environment:\n"
        "      - DEVICE=${DEVICE:-cuda}\n", encoding="utf-8")
    env = parse_compose_environment(compose_file=str(compose), env_file=str(interp))
    assert env == {"DEVICE": "gpu"}


@pytest.mark.skipif(not _docker_compose_available(), reason="docker compose not available")
@pytest.mark.parametrize("contents", [
    "HF_TOKEN=hf_x\nDEVICE=cuda\nCOMPUTE_TYPE=float16\nBATCH_SIZE=16\nPRELOAD_MODEL=large-v3\n",
    "HF_TOKEN=hf_x\n",
    "HF_TOKEN=hf_x\nPRELOAD_MODEL=\nDEFAULT_MODEL=small\nBATCH_SIZE=  8  # comment\n",
    'HF_TOKEN=hf_x\nPRELOAD_MODEL="   "\nASR_BACKEND=qwen3\n',
])
def test_parser_matches_docker_compose(tmp_path, contents):
    path = tmp_path / ".env"
    path.write_text(contents, encoding="utf-8")
    assert parse_compose_environment(env_file=str(path)) == docker_compose_environment(env_file=str(path))


def test_auto_resolver_returns_the_compose_environment():
    env = compose_environment()
    assert env["PRELOAD_MODEL"] == "large-v3"
    assert os.path.exists(DEFAULT_COMPOSE_FILE)
