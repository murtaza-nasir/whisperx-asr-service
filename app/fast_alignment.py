"""
A faster version of the two inner loops of whisperx.align.

whisperx works through the frames of a segment with torch operations on single
numbers, which took more than half of the time of a request. These versions
use the same algorithm and the same 32-bit arithmetic on NumPy arrays, so the
word times are the same (tests/unit/test_fast_alignment.py compares them).
"""

import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)

# The functions of whisperx that install() replaced.
originals = {}


def _change_scores(emission: np.ndarray, tokens, blank_id: int) -> np.ndarray:
    """(frames, tokens): the emission of each token. A character without a
    token (-1) takes the best emission other than the blank."""
    tokens = np.asarray(tokens, dtype=np.int64)
    scores = emission[:, np.maximum(tokens, 0)]
    wildcard = tokens == -1
    if wildcard.any():
        others = emission.copy()
        others[:, blank_id] = -np.inf
        scores[:, wildcard] = others.max(axis=1)[:, None]
    return scores


def get_trellis(emission, tokens, blank_id=0):
    frames, count = emission.size(0), len(tokens)
    trellis = torch.zeros((frames, count))
    trellis[1:, 0] = torch.cumsum(emission[1:, blank_id], 0)
    trellis[0, 1:] = -float("inf")
    trellis[-count + 1:, 0] = float("inf")

    table = trellis.numpy()
    scores = emission.numpy()
    stay = scores[:, blank_id]
    change = _change_scores(scores, tokens, blank_id)[:, 1:]
    for t in range(frames - 1):
        np.maximum(table[t, 1:] + stay[t], table[t, :-1] + change[t], out=table[t + 1, 1:])
    return trellis


def backtrack_beam(trellis, emission, tokens, blank_id=0, beam_width=5):
    from whisperx.alignment import Point

    table, scores = trellis.numpy(), emission.numpy()
    stay = np.exp(scores[:, blank_id]).tolist()
    change = _change_scores(scores, tokens, blank_id)
    t, j = table.shape[0] - 1, table.shape[1] - 1

    # A beam is (token, link); a link is (point, link of the point before it).
    beams = [(j, (Point(j, t, stay[t]), None))]
    while beams[0][0] > 0:
        if t <= 0:
            return None
        row = table[t - 1]
        candidates = []
        for j, link in beams:
            score = float(row[j])
            if score not in (np.inf, -np.inf):
                candidates.append((score, j, link, None))
            if j > 0:
                score = float(row[j - 1])
                if score not in (np.inf, -np.inf):
                    candidates.append((score, j - 1, link, j))
        candidates.sort(key=lambda c: c[0], reverse=True)
        beams = [
            (j, (Point(j, t - 1, stay[t - 1] if left is None
                       else float(np.exp(change[t - 1, left]))), link))
            for _, j, link, left in candidates[:beam_width]
        ]
        if not beams:
            return None
        t -= 1

    j, link = beams[0]
    path = []
    while link is not None:
        path.append(link[0])
        link = link[1]
    return [Point(j, i, stay[i]) for i in range(t)] + path


def install() -> bool:
    """Use these versions in whisperx.align. Returns whether they are used."""
    try:
        from whisperx import alignment
        alignment.Point, alignment.get_trellis, alignment.backtrack_beam
    except (ImportError, AttributeError):
        logger.warning("whisperx.alignment has changed; its own alignment loops are used")
        return False
    originals.setdefault("get_trellis", alignment.get_trellis)
    originals.setdefault("backtrack_beam", alignment.backtrack_beam)
    alignment.get_trellis = get_trellis
    alignment.backtrack_beam = backtrack_beam
    return True
