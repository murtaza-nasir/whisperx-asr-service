"""A cancelled job is reported at once and keeps its room in the admission
queue until the stage at work has ended."""

import asyncio
import os

import pytest

import app.jobs as jobs_mod
from app import cancellation
from app.admission import AdmissionController
from app.job_runner import JobManager, classify_error


def manager(tmp_path, execute):
    controller = AdmissionController(max_inflight_audio_seconds=100)
    return JobManager(controller, execute, jobs_mod.JobStore(str(tmp_path))), controller


def start(jobs, seconds=100.0):
    job = jobs.store.create(params={}, key=str(seconds), filename="a.wav")
    os.makedirs(job.dir, exist_ok=True)
    job.audio_seconds = seconds
    pcm = os.path.join(job.dir, "audio.f32")
    open(pcm, "w").close()
    task = asyncio.create_task(jobs._run(job, pcm))
    job.task = jobs._tasks[job.id] = task
    return job, pcm, task


def test_the_room_is_kept_until_the_stage_ends(tmp_path):
    async def scenario():
        gate, stages = asyncio.Event(), []

        async def execute(pcm, params, enter):
            enter("whisper"); stages.append("whisper")
            await gate.wait()
            enter("align"); stages.append("align")

        jobs, controller = manager(tmp_path, execute)
        job, pcm, task = start(jobs)
        await asyncio.sleep(0.05)
        assert await jobs.cancel(job)
        assert job.status == jobs_mod.CANCELLED
        await asyncio.sleep(0.05)
        assert os.path.exists(cancellation.marker_path(pcm))
        waiting = asyncio.create_task(controller.acquire(100))
        await asyncio.sleep(0.05)
        assert not waiting.done() and not task.done()

        gate.set()
        await asyncio.wait_for(waiting, 2)
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stages == ["whisper"]          # no further stage started
        assert job.status == jobs_mod.CANCELLED
        assert not os.path.exists(pcm) and not os.path.exists(cancellation.marker_path(pcm))
        assert not await jobs.cancel(job)     # a second cancel changes nothing
    asyncio.run(scenario())


def test_a_waiting_job_is_cancelled(tmp_path):
    async def scenario():
        async def execute(pcm, params, enter):
            raise AssertionError("must not run")

        jobs, controller = manager(tmp_path, execute)
        await controller.acquire(100)
        job, pcm, task = start(jobs)
        await asyncio.sleep(0.05)
        await jobs.cancel(job)
        await asyncio.wait({task}, timeout=2)
        assert task.done() and job.status == jobs_mod.CANCELLED and not os.path.exists(pcm)
    asyncio.run(scenario())


def test_every_out_of_memory_message_is_classified():
    for message in ("CUDA out of memory", "CUDA failed with error out of memory"):
        assert classify_error(RuntimeError(message)) == "out_of_memory"
