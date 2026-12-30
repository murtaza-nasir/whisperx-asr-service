"""Optional external ASR backend (ASR_BACKEND=external).

Outsources the transcription stage to an OpenAI-compatible API while
diarization and speaker embeddings keep running locally. Alignment also
runs locally by default. With EXTERNAL_ASR_ALIGNER=provider, the word
timestamps of the provider are used instead.
Two provider shapes are supported, selected by EXTERNAL_ASR_MODE:

- "transcriptions" (default): POST {base}/audio/transcriptions
  (whisper-1, Groq, self-hosted Whisper servers). When the provider
  returns verbose_json with timestamped segments, the existing Wav2Vec2
  alignment stage consumes them directly. Text-only responses fall back
  to the Qwen forced aligner for word timestamps.
- "chat": POST {base}/chat/completions with base64 audio input
  (OpenRouter audio models such as Voxtral, gpt-audio, Gemini; vLLM
  multimodal servers). These return text only, so word timestamps come
  from the Qwen forced aligner, which accepts transcripts from any ASR.

Note: audio is uploaded to the configured provider. This backend is
opt-in and off unless ASR_BACKEND=external is set.
"""
import base64
import bisect
import io
import logging
import math
import os
import time
import unicodedata
import wave
from typing import List, Optional, Tuple

from app.pipeline_run import Result

import numpy as np
import requests

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    """Integer env var; unset, empty or unparseable values give the default.
    (Same rule as app.queue._env_int.)"""
    value = (os.getenv(name) or "").strip()
    try:
        return int(value) if value else default
    except ValueError:
        logger.warning(f"{name}={value!r} is not an integer; using {default}")
        return default


BASE_URL = _env("EXTERNAL_ASR_BASE_URL").rstrip("/")
API_KEY = _env("EXTERNAL_ASR_API_KEY")
MODEL = _env("EXTERNAL_ASR_MODEL")
MODE = _env("EXTERNAL_ASR_MODE", "transcriptions").lower()
if MODE not in ("transcriptions", "chat"):
    logger.warning(
        f"EXTERNAL_ASR_MODE={MODE!r} is not transcriptions or chat; "
        "using transcriptions"
    )
    MODE = "transcriptions"
CHUNK_SECONDS = _env_int("EXTERNAL_ASR_CHUNK_SECONDS", 300)
if CHUNK_SECONDS < 1:
    logger.warning(f"EXTERNAL_ASR_CHUNK_SECONDS={CHUNK_SECONDS!r} is below 1; using 1")
    CHUNK_SECONDS = 1
if MODE != "chat" and CHUNK_SECONDS != 300:
    logger.warning(
        f"EXTERNAL_ASR_CHUNK_SECONDS={CHUNK_SECONDS!r} is used only with "
        "EXTERNAL_ASR_MODE=chat"
    )
TIMEOUT_SECONDS = _env_int("EXTERNAL_ASR_TIMEOUT_SECONDS", 600)
if TIMEOUT_SECONDS < 1:
    logger.warning(f"EXTERNAL_ASR_TIMEOUT_SECONDS={TIMEOUT_SECONDS!r} is below 1; using 1")
    TIMEOUT_SECONDS = 1
# Aligner selection. "auto" (default) uses Wav2Vec2 when the provider
# returns timestamped segments and the Qwen forced aligner otherwise.
# "qwen" forces the Qwen aligner even for timestamped responses, which is
# language-agnostic across its supported set and handles code-switched
# audio; the reverse (Wav2Vec2 for text-only responses) is not possible
# because Wav2Vec2 needs segment timestamps as anchors.
# With "provider", the word timestamps of the provider are used, without a
# local alignment. In chat mode, or when they cannot be used, "auto" applies.
ALIGNER = _env("EXTERNAL_ASR_ALIGNER", "auto").lower()
if ALIGNER not in ("auto", "qwen", "provider"):
    logger.warning(
        f"EXTERNAL_ASR_ALIGNER={ALIGNER!r} is not auto, qwen or provider; "
        "using auto"
    )
    ALIGNER = "auto"

CHAT_INSTRUCTION = (
    "Transcribe this audio verbatim in its original spoken language, with "
    "punctuation. Output only the transcription."
)


def _headers() -> dict:
    headers = {}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    return headers


def _wav_bytes(audio: np.ndarray) -> bytes:
    """Encode float32 mono 16 kHz samples as a 16-bit PCM WAV."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _language_code(value: Optional[str], fallback: Optional[str]) -> Optional[str]:
    """Normalize a provider language ('english', 'en') to an ISO code."""
    if not value:
        return fallback
    value = value.strip().lower()
    if len(value) <= 3:
        return value
    try:
        from whisperx.utils import LANGUAGES  # code -> name

        for code, name in LANGUAGES.items():
            if name.lower() == value:
                return code
    except Exception:
        pass
    return fallback


def _chunks(audio: np.ndarray) -> List[Tuple[float, np.ndarray]]:
    size = CHUNK_SECONDS * SAMPLE_RATE
    return [
        (i / SAMPLE_RATE, audio[i : i + size]) for i in range(0, len(audio), size)
    ]


def _require_config():
    missing = [
        name
        for name, val in (
            ("EXTERNAL_ASR_BASE_URL", BASE_URL),
            ("EXTERNAL_ASR_MODEL", MODEL),
        )
        if not val
    ]
    if missing:
        raise RuntimeError(
            f"ASR_BACKEND=external requires {', '.join(missing)} to be set"
        )


def transcribe(
    audio: np.ndarray,
    language: Optional[str] = None,
    context: Optional[str] = None,
    need_word_timestamps: bool = False,
) -> Result:
    """Transcribe via the configured external API. Returns a Result with a
    whisperx-shaped payload; sets _qwen_align when the provider gave no
    timestamps.

    With EXTERNAL_ASR_ALIGNER=provider and need_word_timestamps, the word
    timestamps of the provider are requested. When they are used,
    _provider_words is set, and no local alignment is run. In chat mode, there
    are no word timestamps."""
    _require_config()
    if MODE == "chat":
        return _transcribe_chat(audio, language, context)
    return _transcribe_endpoint(
        audio, language, context, need_word_timestamps=need_word_timestamps
    )


def _provider_word(raw) -> Optional[dict]:
    """One word of the provider in the format of whisperx, or None when invalid."""
    if not isinstance(raw, dict):
        return None
    text = raw.get("word") or raw.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    start, end = raw.get("start"), raw.get("end")
    if isinstance(start, bool) or isinstance(end, bool):
        return None
    try:
        start, end = float(start), float(end)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(start) and math.isfinite(end)):
        return None
    return {"word": text.strip(), "start": start, "end": end}


def _validated_provider_words(
    payload: dict, raw_segments: list, duration: float
) -> Optional[List[dict]]:
    """The words of the provider, or None when one of them is invalid.

    They are read from `words` in the response, or in its segments. The end of
    a word may be up to one second after the end of the audio, because the
    times are rounded differently."""
    raw_words = payload.get("words")
    if not isinstance(raw_words, list) or not raw_words:
        raw_words = []
        for seg in raw_segments:
            if isinstance(seg, dict) and isinstance(seg.get("words"), list):
                raw_words.extend(seg["words"])
    if not raw_words:
        return None
    words = []
    previous_start = None
    for raw in raw_words:
        word = _provider_word(raw)
        if word is None or word["end"] < word["start"]:
            return None
        if word["start"] < -0.001 or word["end"] > duration + 1.0:
            return None
        if previous_start is not None and word["start"] < previous_start - 1e-6:
            return None
        previous_start = word["start"]
        words.append(word)
    return words or None


def _letters(text: str) -> List[Tuple[str, int]]:
    """The letters and digits of a text with their positions, for a comparison
    without case, spaces and punctuation."""
    return [(c, i) for i, ch in enumerate(text)
            if unicodedata.category(ch)[0] in "LMN" for c in ch.casefold()]


def _words_as_in_text(words: List[dict], texts: List[str]) -> Optional[List[List[dict]]]:
    """The words as they are written in the texts, as one list for each text.

    Some providers return the words without punctuation, and the text of a
    segment is built from its words after the diarization. None when the words
    are not those of the texts, because a part of the text would be lost.
    """
    from app.qwen3_backend import _is_cjk

    full = unicodedata.normalize("NFC", "\n".join(texts))
    letters = _letters(full)
    spans, position = [], 0
    for word in words:
        own = [c for c, _ in _letters(unicodedata.normalize("NFC", word["word"]))]
        if not own:
            continue  # only punctuation, which is taken from the text
        found = letters[position:position + len(own)]
        if [c for c, _ in found] != own:
            return None
        position += len(own)
        first, last = found[0][1], found[-1][1] + 1
        if spans:
            previous = spans[-1]
            gap = full[previous["to"]:first]
            space = max((i for i, ch in enumerate(gap) if ch.isspace()), default=None)
            if space is not None:
                # Up to the last space, the punctuation is part of the previous word
                first = previous["to"] + space + 1
                previous["to"] += len(gap[:space].rstrip())
            elif gap and not _is_cjk(full[previous["to"] - 1]) and not _is_cjk(full[first]):
                # One written word, such as "well-known"
                previous.update(to=last, end=max(previous["end"], word["end"]))
                continue
            else:
                previous["to"] = first
        spans.append({"from": first, "to": last, "letter": found[0][1],
                      "start": word["start"], "end": word["end"]})
    if position != len(letters) or not spans:
        return None
    spans[0]["from"], spans[-1]["to"] = 0, len(full)

    groups: List[List[dict]] = [[] for _ in texts]
    breaks = [i for i, ch in enumerate(full) if ch == "\n"]
    for span in spans:
        groups[bisect.bisect(breaks, span["letter"])].append({
            "word": " ".join(full[span["from"]:span["to"]].split()),
            "start": span["start"], "end": span["end"],
        })
    return groups


def _transcribe_endpoint(
    audio: np.ndarray,
    language: Optional[str],
    context: Optional[str],
    need_word_timestamps: bool = False,
) -> Result:
    url = f"{BASE_URL}/audio/transcriptions"
    base_data = {"model": MODEL, "response_format": "verbose_json"}
    if language:
        base_data["language"] = language
    if context:
        base_data["prompt"] = context

    # Requests in this order until one is accepted: with segments and words,
    # with words only, without word timestamps, and with response_format=json.
    want_provider_words = ALIGNER == "provider" and need_word_timestamps
    attempts = []
    if want_provider_words:
        attempts.append(
            {**base_data, "timestamp_granularities[]": ["segment", "word"]}
        )
        attempts.append({**base_data, "timestamp_granularities[]": ["word"]})
    attempts.append(base_data)
    attempts.append({**base_data, "response_format": "json"})

    wav_bytes = _wav_bytes(audio)
    t0 = time.time()
    resp = None
    for index, data in enumerate(attempts):
        resp = requests.post(
            url,
            headers=_headers(),
            data=data,
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            timeout=TIMEOUT_SECONDS,
        )
        if index == len(attempts) - 1 or resp.status_code not in (400, 422):
            break
        if index < len(attempts) - 2:
            logger.warning(
                "The request for word timestamps was refused by the external ASR "
                f"provider (HTTP {resp.status_code}: {resp.text[:200]}); "
                f"{'retrying with words only' if index == 0 else 'retrying without them'}"
            )
            continue
        if resp.status_code == 400 and "response_format" in resp.text:
            continue
        if want_provider_words:
            continue
        break
    resp.raise_for_status()
    payload = resp.json()

    detected = _language_code(payload.get("language"), language)
    duration = len(audio) / SAMPLE_RATE
    raw_segments = payload.get("segments") or []
    timestamped = [
        s for s in raw_segments if s.get("start") is not None and s.get("end") is not None
    ]
    logger.info(
        f"External ASR ({MODEL}): {len(timestamped)} timestamped segments in "
        f"{time.time()-t0:.1f}s for {duration:.0f}s audio"
    )

    segments = [
        {
            "start": float(s["start"]),
            "end": float(s["end"]),
            "text": (s.get("text") or "").strip(),
        }
        for s in timestamped
        if (s.get("text") or "").strip()
    ]

    if want_provider_words:
        words = _validated_provider_words(payload, raw_segments, duration)
        texts = [" ".join(text.split()) for text in
                 ([s["text"] for s in segments] or [payload.get("text") or ""])]
        if words and any(texts):
            groups = _words_as_in_text(words, texts)
        else:
            groups = [words] if words else None
        if groups:
            payload_result = {"language": detected or "en"}
            segments_from_provider_words = False
            if segments:
                for segment, own_words in zip(segments, groups):
                    segment["words"] = own_words
                payload_result["segments"] = segments
            else:
                from app.qwen3_backend import _words_to_segments

                payload_result["segments"] = _words_to_segments(groups[0])
                segments_from_provider_words = True
            payload_result["word_segments"] = [
                w for s in payload_result["segments"] for w in s["words"]
            ]
            result = Result(
                payload=payload_result,
                _asr_backend="external",
                _provider_words=True,
                _segments_from_provider_words=segments_from_provider_words,
            )
            logger.info(f"External ASR ({MODEL}): {len(result.payload['word_segments'])} word "
                        "timestamps of the provider are used; no local alignment")
            return result
        logger.warning(
            "The word timestamps of the external ASR provider are missing, invalid "
            "or incomplete; using local alignment"
        )

    if timestamped:
        result = Result(
            payload={
                "segments": segments,
                "language": detected or "en",
            },
            _asr_backend="external",
        )
        if ALIGNER == "qwen":
            result._qwen_align = True
            _stash_language_name(result, detected or language)
        return result

    # Text-only response: one chunk-span segment, timestamps come from the
    # Qwen forced aligner downstream.
    text = (payload.get("text") or "").strip()
    result = Result(
        payload={
            "segments": [{"start": 0.0, "end": duration, "text": text}] if text else [],
            "language": detected or "en",
        },
        _asr_backend="external",
        _qwen_align=True,
    )
    _stash_language_name(result, detected or language)
    return result


def _transcribe_chat(
    audio: np.ndarray, language: Optional[str], context: Optional[str]
) -> Result:
    url = f"{BASE_URL}/chat/completions"
    instruction = CHAT_INSTRUCTION
    if language:
        instruction += f" The audio language is {language}."
    if context:
        instruction += f" Context: {context}"

    segments = []
    for start_s, chunk in _chunks(audio):
        end_s = start_s + len(chunk) / SAMPLE_RATE
        body = {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instruction},
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": base64.b64encode(_wav_bytes(chunk)).decode(),
                                "format": "wav",
                            },
                        },
                    ],
                }
            ],
        }
        t0 = time.time()
        resp = requests.post(
            url, headers=_headers(), json=body, timeout=TIMEOUT_SECONDS
        )
        resp.raise_for_status()
        text = (
            resp.json()["choices"][0]["message"].get("content") or ""
        ).strip()
        logger.info(
            f"External ASR chat ({MODEL}) chunk {start_s:.0f}-{end_s:.0f}s: "
            f"{len(text)} chars in {time.time()-t0:.1f}s"
        )
        if text:
            segments.append({"start": start_s, "end": end_s, "text": text})

    result = Result(
        payload={
            "segments": segments,
            "language": language or "en",
        },
        _asr_backend="external",
        _qwen_align=True,
    )
    _stash_language_name(result, language)
    return result


def _stash_language_name(result: Result, language: Optional[str]) -> None:
    """Store the full language name the Qwen aligner expects, when known."""
    try:
        from app.qwen3_backend import _language_name

        result._language_name = _language_name(language)
    except Exception:
        result._language_name = None
