"""
Ray stage-handle executor for the Pipeline planner.

Adapts Ray Serve stage handles to the asynchronous StageExecutor protocol.
Each stage call goes through the injected call function, which in the Split
strategy is the ingress accounting wrapper used for health and busy
detection.
"""

from typing import Any, Awaitable, Callable

from app.pipeline_run import PipelineRequest, Result


class RayStageExecutor:
    """Run the Transcribe, Align and Diarize stages on Ray Serve handles."""

    def __init__(
        self,
        whisper_handle: Any,
        align_handle: Any,
        diarize_handle: Any,
        call: Callable[..., Awaitable[Any]],
    ) -> None:
        self._whisper = whisper_handle
        self._align = align_handle
        self._diarize = diarize_handle
        self._call = call

    async def transcribe(
        self, audio: Any, request: PipelineRequest, need_word_timestamps: bool
    ) -> Result:
        return await self._call(
            "whisper",
            self._whisper.transcribe,
            audio,
            model_name=request.model,
            language=request.language,
            task=request.task,
            initial_prompt=request.initial_prompt,
            hotwords=request.hotwords,
            need_word_timestamps=need_word_timestamps,
        )

    async def align(self, audio: Any, result: Result) -> Result:
        return await self._call(
            "align", self._align.align, audio, result,
        )

    async def diarize(
        self, audio: Any, result: Result, request: PipelineRequest
    ) -> Result:
        return await self._call(
            "diarize",
            self._diarize.diarize,
            audio,
            result,
            num_speakers=request.num_speakers,
            min_speakers=request.min_speakers,
            max_speakers=request.max_speakers,
            return_speaker_embeddings=request.return_speaker_embeddings,
        )


__all__ = ["RayStageExecutor"]
