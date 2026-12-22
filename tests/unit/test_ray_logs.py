"""Ray's logs may not fill the file system they are on."""

import os

import pytest

from app import ray_settings, watchdog


def make_logs(tmp_path):
    logs = tmp_path / "ray" / "session_1" / "logs"
    (logs / "serve").mkdir(parents=True)
    sizes = {"raylet.out.1": 50, "gcs_server.out": 30, "worker-1.log": 20, "serve/small.log": 1}
    for name, kb in sizes.items():
        (logs / name).write_bytes(b"x" * kb * 1024)
    (tmp_path / "ray" / "session_1" / "node_ip_address.json").write_bytes(b"x" * 80 * 1024)
    return logs


def used(limit_kb):
    def pct(directory):
        total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(directory) for f in fs)
        return 100.0 * total / 1024 / limit_kb
    return pct


@pytest.fixture(autouse=True)
def small_file_system(monkeypatch):
    monkeypatch.setattr(watchdog, "total_bytes", lambda path: 255 * 1024)


def test_nothing_is_trimmed_where_something_else_fills_the_disk(tmp_path, monkeypatch):
    logs = make_logs(tmp_path)
    monkeypatch.setattr(watchdog, "total_bytes", lambda path: 500 * 1024 ** 3)
    assert watchdog.trim_ray_logs(str(tmp_path), lambda path: 75.0) == 0
    assert (logs / "raylet.out.1").exists()


def test_nothing_is_trimmed_while_there_is_room(tmp_path):
    logs = make_logs(tmp_path)
    assert watchdog.trim_ray_logs(str(tmp_path), used(1000)) == 0
    assert (logs / "raylet.out.1").exists()


def test_rotated_files_go_first_then_the_largest_open_file(tmp_path):
    logs = make_logs(tmp_path)
    assert watchdog.trim_ray_logs(str(tmp_path), used(255)) == 2
    assert not (logs / "raylet.out.1").exists()
    assert (logs / "gcs_server.out").stat().st_size == 0
    assert (logs / "worker-1.log").stat().st_size == 20 * 1024
    assert (tmp_path / "ray" / "session_1" / "node_ip_address.json").stat().st_size == 80 * 1024


def test_a_missing_directory_is_ignored():
    assert watchdog.trim_ray_logs("/does/not/exist") == 0


def test_the_cpus_cover_every_replica(monkeypatch):
    for name in ("WHISPER_NUM_REPLICAS", "ALIGN_NUM_REPLICAS", "DIARIZE_NUM_REPLICAS"):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    monkeypatch.setenv("NUM_GPU_REPLICAS", "1")
    assert ray_settings.num_cpus() == 8
    monkeypatch.setenv("NUM_GPU_REPLICAS", "4")
    assert ray_settings.num_cpus() == 15
    monkeypatch.setenv("ALIGN_NUM_REPLICAS", "1")
    assert ray_settings.num_cpus() == 12
