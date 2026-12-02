"""Simple-mode GPU queue: MAX_QUEUE_SIZE is enforced and a cancelled waiter
gives its slot back (issue #40).

Runs without a model or a GPU: the queued function is a blocking call that
waits on a threading.Event.
"""

import asyncio
import importlib
import threading
import time

import pytest

from test_model_selection import _drop_app_modules


@pytest.fixture
def queue_mod(monkeypatch):
    """Import app.queue fresh with the given MAX_QUEUE_SIZE/GPU_CONCURRENCY."""
    def _load(max_queue_size="32", gpu_concurrency="1"):
        for key in ("MAX_QUEUE_SIZE", "GPU_CONCURRENCY"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("MAX_QUEUE_SIZE", max_queue_size)
        monkeypatch.setenv("GPU_CONCURRENCY", gpu_concurrency)
        _drop_app_modules()
        return importlib.import_module("app.queue")
    yield _load
    _drop_app_modules()


def blocking(release):
    def _run():
        release.wait(10)
        return "ok"
    return _run


async def wait_for(predicate, timeout=5.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition was not met before the timeout")
        await asyncio.sleep(0.01)


def test_a_waiter_over_the_limit_is_refused_without_waiting(queue_mod):
    queue = queue_mod("1", "1")
    assert queue.MAX_QUEUE_SIZE == 1
    release = threading.Event()

    async def scenario():
        first = asyncio.create_task(queue.run_in_queue(blocking(release)))
        await wait_for(lambda: queue.get_queue_metrics()["requests_in_flight"] == 1)
        second = asyncio.create_task(queue.run_in_queue(blocking(release)))
        await wait_for(lambda: queue.get_queue_metrics()["requests_queued"] == 1)

        started = time.monotonic()
        with pytest.raises(queue.QueueFull) as info:
            await queue.run_in_queue(blocking(release))
        assert time.monotonic() - started < 1, "QueueFull must be raised, not waited out"
        assert info.value.max_queue_size == 1
        assert info.value.retry_after >= 1
        assert "queue is full" in str(info.value)
        # The refused request took no slot.
        assert queue.get_queue_metrics()["requests_queued"] == 1

        release.set()
        assert await asyncio.gather(first, second) == ["ok", "ok"]

    asyncio.run(scenario())
    assert queue.get_queue_metrics()["requests_queued"] == 0


def test_exactly_max_queue_size_waiters_are_accepted(queue_mod):
    queue = queue_mod("2", "1")
    release = threading.Event()

    async def scenario():
        holder = asyncio.create_task(queue.run_in_queue(blocking(release)))
        await wait_for(lambda: queue.get_queue_metrics()["requests_in_flight"] == 1)
        waiters = [asyncio.create_task(queue.run_in_queue(blocking(release)))
                   for _ in range(2)]
        await wait_for(lambda: queue.get_queue_metrics()["requests_queued"] == 2)
        # The in-flight holder does not consume a waiting slot; the next is refused.
        with pytest.raises(queue.QueueFull):
            await queue.run_in_queue(blocking(release))
        release.set()
        assert await asyncio.gather(holder, *waiters) == ["ok", "ok", "ok"]

    asyncio.run(scenario())


def test_a_cancelled_waiter_gives_its_slot_back(queue_mod):
    queue = queue_mod("1", "1")
    release = threading.Event()

    async def scenario():
        holder = asyncio.create_task(queue.run_in_queue(blocking(release)))
        await wait_for(lambda: queue.get_queue_metrics()["requests_in_flight"] == 1)
        waiter = asyncio.create_task(queue.run_in_queue(blocking(release)))
        await wait_for(lambda: queue.get_queue_metrics()["requests_queued"] == 1)

        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert queue.get_queue_metrics()["requests_queued"] == 0

        # With the slot back, a replacement is accepted instead of getting 503.
        again = asyncio.create_task(queue.run_in_queue(blocking(release)))
        await wait_for(lambda: queue.get_queue_metrics()["requests_queued"] == 1)
        release.set()
        assert await asyncio.gather(holder, again) == ["ok", "ok"]

    asyncio.run(scenario())
    assert queue.get_queue_metrics()["requests_queued"] == 0


@pytest.mark.parametrize("value", ["0", "-1"])
def test_a_non_positive_limit_means_unlimited(queue_mod, value):
    queue = queue_mod(value, "1")
    assert queue.MAX_QUEUE_SIZE == 0
    release = threading.Event()

    async def scenario():
        holder = asyncio.create_task(queue.run_in_queue(blocking(release)))
        await wait_for(lambda: queue.get_queue_metrics()["requests_in_flight"] == 1)
        waiters = [asyncio.create_task(queue.run_in_queue(blocking(release)))
                   for _ in range(3)]
        await wait_for(lambda: queue.get_queue_metrics()["requests_queued"] == 3)
        release.set()
        assert await asyncio.gather(holder, *waiters) == ["ok"] * 4

    asyncio.run(scenario())
