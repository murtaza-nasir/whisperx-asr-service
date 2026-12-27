"""Simple-mode GPU queue: a cancelled waiter is no longer counted (#40),
and MAX_QUEUE_SIZE limits only the requests waiting for the GPU."""

import asyncio
import threading

import pytest

import app.queue as queue


async def _until(predicate):
    for _ in range(500):
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition was not met in time")


def _reset_queue(monkeypatch, max_queue_size):
    monkeypatch.setattr(queue, "_gpu_semaphore", None)
    monkeypatch.setattr(queue, "_requests_queued", 0)
    monkeypatch.setattr(queue, "_requests_in_flight", 0)
    monkeypatch.setattr(queue, "_requests_rejected", 0)
    monkeypatch.setattr(queue, "MAX_QUEUE_SIZE", max_queue_size)


def test_a_cancelled_waiter_is_no_longer_counted(monkeypatch):
    monkeypatch.setattr(queue, "_gpu_semaphore", None)
    monkeypatch.setattr(queue, "_requests_queued", 0)
    monkeypatch.setattr(queue, "_requests_in_flight", 0)
    release = threading.Event()

    async def scenario():
        holder = asyncio.create_task(queue.run_in_queue(release.wait, 10))
        await _until(lambda: queue.get_queue_metrics()["requests_in_flight"] == 1)
        waiter = asyncio.create_task(queue.run_in_queue(release.wait, 10))
        await _until(lambda: queue.get_queue_metrics()["requests_queued"] == 1)
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
        assert queue.get_queue_metrics()["requests_queued"] == 0
        release.set()
        assert await holder is True

    try:
        asyncio.run(scenario())
    finally:
        release.set()
    assert queue.get_queue_metrics()["requests_in_flight"] == 0


def test_the_third_waiter_is_rejected_immediately_and_counters_stay_clean(monkeypatch):
    """MAX_QUEUE_SIZE=2 with one request executing: two may wait (the
    executing one does not count) and the next is refused at once, without
    being counted as queued or in flight. After release/cancel every
    counter but requests_rejected is back at zero."""
    _reset_queue(monkeypatch, 2)
    release = threading.Event()

    async def scenario():
        holder = asyncio.create_task(queue.run_in_queue(release.wait, 10))
        await _until(lambda: queue.get_queue_metrics()["requests_in_flight"] == 1)
        first = asyncio.create_task(queue.run_in_queue(release.wait, 10))
        second = asyncio.create_task(queue.run_in_queue(release.wait, 10))
        await _until(lambda: queue.get_queue_metrics()["requests_queued"] == 2)

        with pytest.raises(queue.QueueFull) as info:
            await queue.run_in_queue(release.wait, 10)
        rejected = info.value
        assert rejected.reason == "queue_full"
        assert rejected.retry_after == 30
        assert rejected.snapshot["requests_queued"] == 2
        assert rejected.snapshot["requests_in_flight"] == 1
        assert rejected.snapshot["max_queue_size"] == 2
        assert rejected.snapshot["requests_rejected"] == 1
        assert rejected.body()["reason"] == "queue_full"

        metrics = queue.get_queue_metrics()
        assert metrics["requests_queued"] == 2
        assert metrics["requests_in_flight"] == 1
        assert metrics["requests_rejected"] == 1

        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        assert queue.get_queue_metrics()["requests_queued"] == 1
        release.set()
        assert await holder is True
        assert await second is True

    try:
        asyncio.run(scenario())
    finally:
        release.set()
    metrics = queue.get_queue_metrics()
    assert metrics["requests_queued"] == 0
    assert metrics["requests_in_flight"] == 0
    assert metrics["requests_rejected"] == 1


@pytest.mark.parametrize("max_queue_size", [0, -1])
def test_a_nonpositive_limit_means_unlimited(monkeypatch, max_queue_size):
    _reset_queue(monkeypatch, max_queue_size)
    release = threading.Event()

    async def scenario():
        holder = asyncio.create_task(queue.run_in_queue(release.wait, 10))
        await _until(lambda: queue.get_queue_metrics()["requests_in_flight"] == 1)
        waiters = [asyncio.create_task(queue.run_in_queue(release.wait, 10))
                   for _ in range(3)]
        await _until(lambda: queue.get_queue_metrics()["requests_queued"] == 3)
        assert queue.get_queue_metrics()["requests_rejected"] == 0
        for waiter in waiters:
            waiter.cancel()
        await asyncio.gather(*waiters, return_exceptions=True)
        release.set()
        assert await holder is True

    try:
        asyncio.run(scenario())
    finally:
        release.set()
    metrics = queue.get_queue_metrics()
    assert metrics["requests_queued"] == 0
    assert metrics["requests_in_flight"] == 0
    assert metrics["requests_rejected"] == 0


def test_enforce_limit_false_is_exempt_even_when_the_queue_is_full(monkeypatch):
    _reset_queue(monkeypatch, 1)
    release = threading.Event()

    async def scenario():
        holder = asyncio.create_task(queue.run_in_queue(release.wait, 10))
        await _until(lambda: queue.get_queue_metrics()["requests_in_flight"] == 1)
        waiter = asyncio.create_task(queue.run_in_queue(release.wait, 10))
        await _until(lambda: queue.get_queue_metrics()["requests_queued"] == 1)

        exempt = asyncio.create_task(
            queue.run_in_queue(release.wait, 10, enforce_limit=False))
        await _until(lambda: queue.get_queue_metrics()["requests_queued"] == 2)
        assert queue.get_queue_metrics()["requests_rejected"] == 0

        waiter.cancel()
        exempt.cancel()
        await asyncio.gather(waiter, exempt, return_exceptions=True)
        release.set()
        assert await holder is True

    try:
        asyncio.run(scenario())
    finally:
        release.set()
    metrics = queue.get_queue_metrics()
    assert metrics["requests_queued"] == 0
    assert metrics["requests_in_flight"] == 0
    assert metrics["requests_rejected"] == 0


def test_queue_full_is_an_unavailable_job_error():
    from app.job_runner import classify_error

    assert classify_error(queue.QueueFull(snapshot={})) == "unavailable"
