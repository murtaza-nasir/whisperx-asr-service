"""Alignment keeps the detected language on the result (#79).

whisperx.align returns a new dict that holds only segments and word_segments;
the language Whisper detected must survive so the API response reports it
instead of falling back to "en".
"""

import numpy as np

from test_model_selection import fresh  # noqa: F401  (fixture)


def test_alignment_keeps_the_detected_language(fresh):
    p = fresh()
    result = p.align(
        np.zeros(16000, np.float32),
        {"language": "ru", "segments": [{"text": "hello", "start": 0.0, "end": 1.0}]},
    )
    assert result["segments"][0]["words"]  # alignment ran and replaced the segments
    assert result["language"] == "ru"
