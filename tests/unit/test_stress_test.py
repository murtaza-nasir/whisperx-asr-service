"""The stress test script reads audio from a configurable directory.

The default remains the project ``testfiles/`` directory. A missing or
non-directory ``--files-dir`` value stops the script before any service
contact, and an empty directory is reported by the runner naming the
directory that was searched.
"""

import importlib.util
import inspect
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
STRESS_TEST_PATH = REPO_ROOT / "tests" / "stress_test.py"


@pytest.fixture(scope="module")
def stress():
    """Load ``tests/stress_test.py``, which is a script, not a package module."""
    spec = importlib.util.spec_from_file_location("stress_test_script", STRESS_TEST_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_main(stress, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["stress_test.py", *argv])
    return stress.main()


def test_default_files_dir_is_the_project_testfiles_directory(stress):
    assert stress.TEST_FILES_DIR.resolve() == (REPO_ROOT / "testfiles").resolve()
    parameter = inspect.signature(stress.run_stress_test).parameters["files_dir"]
    assert parameter.default == stress.TEST_FILES_DIR


def test_help_lists_files_dir_with_its_default(stress, monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "250")
    with pytest.raises(SystemExit) as excinfo:
        run_main(stress, monkeypatch, "--help")
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "--files-dir" in out
    assert str(stress.TEST_FILES_DIR) in " ".join(out.split())


@pytest.mark.parametrize("make_file", [False, True], ids=["missing", "regular-file"])
def test_files_dir_must_be_a_directory_before_service_contact(
    stress, monkeypatch, capsys, tmp_path, make_file
):
    target = tmp_path / ("not-a-directory.mp3" if make_file else "missing-directory")
    if make_file:
        target.write_bytes(b"not a directory")

    calls = []

    def fail_if_contacted(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("the service must not be contacted")

    monkeypatch.setattr(stress.requests, "get", fail_if_contacted)
    with pytest.raises(SystemExit) as excinfo:
        run_main(
            stress,
            monkeypatch,
            "--url", "http://127.0.0.1:9",
            "--files-dir", str(target),
        )
    assert excinfo.value.code == 1
    assert calls == []
    out = capsys.readouterr().out
    assert "--files-dir" in out
    assert str(target.resolve()) in out


def test_files_dir_expands_the_user_home(stress, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(SystemExit) as excinfo:
        run_main(
            stress,
            monkeypatch,
            "--url", "http://127.0.0.1:9",
            "--files-dir", "~/missing-directory",
        )
    assert excinfo.value.code == 1
    assert str((tmp_path / "missing-directory").resolve()) in capsys.readouterr().out


def test_empty_files_dir_is_reported_after_the_health_check(
    stress, monkeypatch, capsys, tmp_path
):
    class FakeHealthResponse:
        def json(self):
            return {"serve_mode": "simple"}

    monkeypatch.setattr(
        stress.requests, "get", lambda *args, **kwargs: FakeHealthResponse()
    )
    with pytest.raises(SystemExit) as excinfo:
        run_main(
            stress,
            monkeypatch,
            "--url", "http://127.0.0.1:9",
            "--files-dir", str(tmp_path),
        )
    assert excinfo.value.code == 1
    out = capsys.readouterr().out
    assert "Service healthy" in out
    assert f"No .mp3 files found in {tmp_path.resolve()}" in out


def test_run_stress_test_empty_dir_exits_naming_the_dir(stress, capsys, tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        stress.run_stress_test(
            base_url="http://127.0.0.1:9",
            endpoint="asr",
            workers=1,
            rounds=1,
            model="tiny",
            diarize=False,
            files_dir=tmp_path,
        )
    assert excinfo.value.code == 1
    out = capsys.readouterr().out
    assert f"No .mp3 files found in {tmp_path}" in out


def test_run_stress_test_reads_mp3_files_from_the_callers_dir(
    stress, monkeypatch, tmp_path
):
    (tmp_path / "clip.mp3").write_bytes(b"fake audio")
    (tmp_path / "notes.txt").write_text("not audio", encoding="utf-8")

    seen = []

    def fake_send(base_url, file_path, model="large-v3", diarize=True):
        seen.append(file_path)
        return stress.RequestResult(
            file=file_path.name,
            status_code=200,
            latency=0.01,
            response_size=len(b"fake audio"),
        )

    monkeypatch.setattr(stress, "send_asr_request", fake_send)
    report = stress.run_stress_test(
        base_url="http://127.0.0.1:9",
        endpoint="asr",
        workers=1,
        rounds=2,
        model="tiny",
        diarize=False,
        files_dir=tmp_path,
    )

    assert seen == [tmp_path / "clip.mp3", tmp_path / "clip.mp3"]
    assert report.total_files == 2
    assert [result.file for result in report.results] == ["clip.mp3", "clip.mp3"]
