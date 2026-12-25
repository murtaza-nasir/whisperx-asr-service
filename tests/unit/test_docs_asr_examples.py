"""The /asr examples in the docs send only audio_file as a form field.

FastAPI reads every other /asr parameter from the query string and silently
ignores a multipart field with the same name, so an example that uses -F for
one of them documents a request that runs with the defaults.
"""

import os
import re

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DOC_FILES = ("README.md", "docs/api-documentation.md", "DOCKERHUB.md", "SETUP_GUIDE.md", "test-api.sh")

QUERY_PARAMETERS = (
    "task", "language", "initial_prompt", "hotwords", "word_timestamps",
    "output_format", "output", "model", "num_speakers", "min_speakers",
    "max_speakers", "diarize", "enable_diarization", "return_speaker_embeddings",
)

# -F "name=..." / -F 'name=...' / -F name=...
FORM_FIELD = re.compile(r"-F\s+[\"']?([A-Za-z_][A-Za-z0-9_]*)=")


def curl_commands(text):
    """Yield (first_line_number, joined_command) for every curl invocation,
    following its backslash continuations."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].lstrip().startswith("curl "):
            i += 1
            continue
        start = i
        parts = []
        while i < len(lines):
            parts.append(lines[i])
            if not lines[i].rstrip().endswith("\\"):
                break
            i += 1
        yield start + 1, " ".join(part.rstrip().rstrip("\\").strip() for part in parts)
        i += 1


def misplaced_fields(command):
    # Only the /asr endpoint: the OpenAI examples legitimately use -F "model=..." .
    if "/asr" not in command:
        return []
    return [name for name in FORM_FIELD.findall(command) if name in QUERY_PARAMETERS]


@pytest.mark.parametrize("name", DOC_FILES)
def test_asr_examples_use_query_parameters(name):
    with open(os.path.join(REPO_ROOT, name), encoding="utf-8") as f:
        text = f.read()
    offenders = [
        f"{name}:{line}: {', '.join(fields)} sent as form field(s): {command}"
        for line, command in curl_commands(text)
        for fields in [misplaced_fields(command)]
        if fields
    ]
    assert not offenders, "\n".join(offenders)


def test_the_scanner_flags_a_documented_style_example():
    """Positive control: the old README shape is detected."""
    example = '\n'.join([
        'curl -X POST http://localhost:9000/asr \\',
        '  -F "audio_file=@video.mp4" \\',
        '  -F "output_format=srt" \\',
        '  -F "diarize=false"',
    ])
    [(line, command)] = list(curl_commands(example))
    assert line == 1
    assert misplaced_fields(command) == ["output_format", "diarize"]
