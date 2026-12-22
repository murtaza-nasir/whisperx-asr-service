"""
Assigning speakers to the segments and words of a transcript.

whisperx.assign_word_speakers scans every speaker turn for every word, which
takes about 20 seconds for a transcript of four hours. The turns are sorted
by their start here, so the turns of a word are found by bisection. They
normally do not overlap (one speaker at a time), but they do when pyannote
fills short pauses (DIARIZE_MIN_DURATION_OFF above 0).
"""

from typing import Iterable, Tuple

import numpy as np


class SpeakerTurns:
    """Speaker turns as (start, end, speaker)."""

    def __init__(self, turns: Iterable[Tuple[float, float, str]]):
        turns = sorted(turns)
        self.starts = np.array([t[0] for t in turns], dtype=float)
        self.ends = np.array([t[1] for t in turns], dtype=float)
        self.speakers = [t[2] for t in turns]
        # The latest end up to each turn; unlike the ends, it never decreases
        self.reach = np.maximum.accumulate(self.ends) if turns else self.ends

    def speaker_of(self, start: float, end: float, nearest: bool = False):
        """The speaker who talks longest between start and end, or None. With
        `nearest`, the closest turn counts when nobody talks in that time."""
        first = int(np.searchsorted(self.reach, start, side="right"))
        last = int(np.searchsorted(self.starts, end, side="left"))
        totals = {}
        for i in range(first, last):
            overlap = min(end, self.ends[i]) - max(start, self.starts[i])
            if overlap > 0:
                totals[self.speakers[i]] = totals.get(self.speakers[i], 0.0) + overlap
        if totals:
            return min(totals, key=lambda speaker: (-totals[speaker], speaker))
        if nearest and self.speakers:
            # The turn that ended last before the word, and the next one
            candidates = [i for i in (last,) if i < len(self.speakers)]
            if last:
                candidates.insert(0, int(np.argmax(self.ends[:last])))
            return self.speakers[min(candidates, key=lambda i: max(
                self.starts[i] - end, start - self.ends[i]))]
        return None


def assign_speakers(turns: SpeakerTurns, result: dict, fill_nearest: bool = False) -> dict:
    """Add "speaker" to the segments and words, where one is found."""
    for segment in result.get("segments", []):
        for item in [segment, *segment.get("words", [])]:
            if "start" in item and "end" in item:
                speaker = turns.speaker_of(item["start"], item["end"], fill_nearest)
                if speaker is not None:
                    item["speaker"] = speaker
    return result
