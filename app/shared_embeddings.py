"""
Computing the speaker embeddings of a chunk in one pass.

pyannote runs its embedding network once for each (chunk, speaker) pair, on
the same audio with another mask. The masks are used only in the last pooling
layer, and the WeSpeaker models accept the masks of all speakers at once, so
one pass per chunk gives the same embeddings with a third of the work.

See https://github.com/pyannote/pyannote-audio/issues/2050.
"""

import logging
import math
import types

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _masks_of(segmentation: np.ndarray, exclude_overlap: bool, min_frames: float) -> np.ndarray:
    """(chunks, frames, speakers) activity -> (chunks, speakers, frames) masks,
    chosen as in pyannote: speech without overlap where there is enough of it."""
    masks = np.nan_to_num(segmentation, nan=0.0).astype(np.float32)
    if exclude_overlap:
        alone = np.sum(segmentation, axis=2, keepdims=True) < 2
        clean = np.nan_to_num(segmentation * alone, nan=0.0).astype(np.float32)
        enough = clean.sum(axis=1, keepdims=True) > min_frames
        masks = np.where(enough, clean, masks)
    return masks.transpose(0, 2, 1)


def _get_embeddings(self, file, binary_segmentations, exclude_overlap=False, hook=None):
    if self.training:
        return self._embeddings_per_speaker(
            file, binary_segmentations, exclude_overlap=exclude_overlap, hook=hook)
    window = binary_segmentations.sliding_window
    num_chunks, num_frames, _ = binary_segmentations.data.shape
    min_frames = -1.0
    if exclude_overlap:
        num_samples = window.duration * self._embedding.sample_rate
        min_frames = math.ceil(num_frames * self._embedding.min_num_samples / num_samples)

    size = max(1, self.embedding_batch_size)
    total = math.ceil(num_chunks / size)
    if hook is not None:
        hook("embeddings", None, total=total, completed=0)
    batches = []
    for done, first in enumerate(range(0, num_chunks, size), 1):
        chunks = range(first, min(first + size, num_chunks))
        waveforms = torch.stack([self._audio.crop(file, window[c], mode="pad")[0] for c in chunks])
        masks = _masks_of(binary_segmentations.data[chunks.start:chunks.stop],
                          exclude_overlap, min_frames)
        batches.append(self._embedding(waveforms, masks=torch.from_numpy(masks)))
        if hook is not None:
            hook("embeddings", batches[-1], total=total, completed=done)
    return np.concatenate(batches)


def share_embedding_passes(pipeline) -> bool:
    """Use one pass per chunk in this pyannote pipeline, when its embedding
    model accepts the masks of several speakers. Returns whether it does."""
    model = getattr(getattr(pipeline, "_embedding", None), "model_", None)
    if not type(model).__name__.startswith("WeSpeaker") or not hasattr(pipeline, "get_embeddings"):
        logger.info("Speaker embeddings: one pass per speaker (model without shared passes)")
        return False
    pipeline._embeddings_per_speaker = pipeline.get_embeddings
    pipeline.get_embeddings = types.MethodType(_get_embeddings, pipeline)
    logger.info("Speaker embeddings: one pass per chunk")
    return True
