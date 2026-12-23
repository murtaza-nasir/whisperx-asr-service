"""Simple-mode GPU queue: a cancelled waiter is no longer counted (#40)."""

import asyncio
import threading

import app.queue as queue


async def _until(predicate):
    for _ in range(500):
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition was not met in time")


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
