"""
Local stage executor for the Pipeline planner.

Adapts the synchronous local Pipeline stages to the asynchronous
StageExecutor protocol. The stages run in a worker thread inside the GPU
queue, so the async methods call them directly and return their Result
objects unchanged.
"""

from typing import Any, Callable, Optional

from app.pipeline_run import PipelineRequest, Result


class LocalStageExecutor:
    """Run the local Transcribe, Align and Diarize stages.

    The stage callables can be injected for tests. By default each call
    resolves the corresponding function from app.pipeline, which keeps this
    module free of ML imports at import time.
    """

    def __init__(
        self,
        transcribe: Optional[Callable[..., Result]] = None,
        align: Optional[Callable[..., Result]] = None,
        diarize: Optional[Callable[..., Result]] = None,
    ) -> None:
        self._transcribe = transcribe
        self._align = align
        self._diarize = diarize

    def _local(self, name: str, injected):
        if injected is not None:
            return injected
        from app import pipeline

        return getattr(pipeline, name)

    async def transcribe(
        self, audio: Any, request: PipelineRequest, need_word_timestamps: bool
    ) -> Result:
        return self._local("transcribe", self._transcribe)(
            audio,
            model_name=request.model,
            language=request.language,
            task=request.task,
            initial_prompt=request.initial_prompt,
            hotwords=request.hotwords,
            need_word_timestamps=need_word_timestamps,
        )

    async def align(self, audio: Any, result: Result) -> Result:
        return self._local("align", self._align)(audio, result)

    async def diarize(
        self, audio: Any, result: Result, request: PipelineRequest
    ) -> Result:
        return self._local("diarize", self._diarize)(
            audio,
            result,
            num_speakers=request.num_speakers,
            min_speakers=request.min_speakers,
            max_speakers=request.max_speakers,
            return_speaker_embeddings=request.return_speaker_embeddings,
        )


__all__ = ["LocalStageExecutor"]
