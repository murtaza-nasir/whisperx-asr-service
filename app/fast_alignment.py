"""
A faster version of whisperx.align with the same result.

In whisperx, the frames of a segment are processed with torch operations on
single numbers. More than half of the time of a request was spent there. In
get_trellis and backtrack_beam, the same algorithm and the same 32-bit
arithmetic are applied to NumPy arrays. In align, the sentence splitter is
loaded once for each language, and the words are built without pandas; in
whisperx, it is loaded for each segment. The results are compared in
tests/unit/test_fast_alignment.py.
"""

import functools
import hashlib
import inspect
import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)

# The functions of whisperx that install() replaced.
originals = {}

# SHA-256 of the source of each whisperx.alignment.align that align() below was
# compared with. For any other source, the align of whisperx is used.
KNOWN_ALIGN_SOURCES = {
    "5de41f21905b25275969d16811256a840e171b4ddadc0a7a028907f51301b322",
}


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


@functools.lru_cache(maxsize=None)
def _sentence_splitter(language: str):
    from whisperx import alignment

    name = f"tokenizers/punkt_tab/{alignment.PUNKT_LANGUAGES.get(language, 'english')}.pickle"
    try:
        return alignment.nltk_load(name)
    except LookupError:
        alignment.nltk.download("punkt_tab", quiet=True)
        return alignment.nltk_load(name)


def _word_ranges(text: str, first: int, last: int, spaces: bool):
    """Character ranges of the words in text[first:last]. Without spaces in
    the language, each character is a word."""
    start = first
    for i in range(first, last):
        if i == last - 1 or not spaces or text[i + 1] == " ":
            yield range(start, i + 1)
            start = i + 1


def _sentence(text: str, span, times, spaces: bool) -> dict:
    """The aligned segment of one sentence. `times` has (start, end, score)
    for each character, or None for the spaces around the text."""
    first, end = span
    last = min(end + 1, len(text))      # includes the character after the sentence, as in whisperx
    timed = [i for i in range(first, last) if times[i] is not None]
    letters = [i for i in timed if text[i] != " "]
    words = []
    for characters in _word_ranges(text, first, last, spaces):
        word = {"word": "".join(text[i] for i in characters).strip()}
        if not word["word"]:
            continue
        found = [times[i] for i in characters if text[i] != " " and times[i] is not None]
        if found:
            word["start"] = min(f[0] for f in found)
            word["end"] = max(f[1] for f in found)
            # np.round, as in whisperx; some results of round() are different.
            word["score"] = float(np.round(np.mean([f[2] for f in found]), 3))
        words.append(word)
    return {
        "start": min((times[i][0] for i in timed), default=np.nan),
        "end": max((times[i][1] for i in letters), default=np.nan),
        "text": text[first:end],
        "words": words,
    }


def _merge_sentences(sentences: list, spaces: bool, interpolate_method: str) -> list:
    """Order by time; sentences with the same times become one segment."""
    keys = {(s["start"], s["end"]) for s in sentences}
    if len(keys) == len(sentences) and not any(np.isnan(k).any() for k in keys):
        return sorted(sentences, key=lambda s: (s["start"], s["end"]))

    import pandas as pd
    from whisperx.utils import interpolate_nans

    table = pd.DataFrame(sentences)
    for column in ("start", "end"):
        table[column] = interpolate_nans(table[column], method=interpolate_method)
    joined = {"text": (" " if spaces else "").join, "words": "sum"}
    return table.groupby(["start", "end"], as_index=False).agg(joined).to_dict("records")


def align(transcript, model, align_model_metadata, audio, device,
          interpolate_method="nearest", return_char_alignments=False,
          print_progress=False, combined_progress=False):
    """whisperx.align. Character times and progress output are left to the
    version of whisperx."""
    from whisperx import alignment

    if return_char_alignments or print_progress:
        return originals["align"](
            transcript, model, align_model_metadata, audio, device, interpolate_method,
            return_char_alignments, print_progress, combined_progress)

    if not torch.is_tensor(audio):
        if isinstance(audio, str):
            audio = alignment.load_audio(audio)
        audio = torch.from_numpy(audio)
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)
    rate = alignment.SAMPLE_RATE
    duration = audio.shape[1] / rate

    dictionary = align_model_metadata["dictionary"]
    language = align_model_metadata["language"]
    model_type = align_model_metadata["type"]
    spaces = language not in alignment.LANGUAGES_WITHOUT_SPACES
    blank_id = 0
    for char, code in dictionary.items():
        if char in ("[pad]", "<pad>"):
            blank_id = code

    segments = []
    for segment in transcript:
        t1, t2, text = segment["start"], segment["end"], segment["text"]
        unaligned = {"start": t1, "end": t2, "text": text, "words": [], "chars": None}

        leading = len(text) - len(text.lstrip())
        positions = range(leading, len(text.rstrip()))
        if not positions:
            logger.warning(f"Failed to align a segment at {t1}s: no characters to align")
            segments.append(unaligned)
            continue
        if t1 >= duration:
            logger.warning(f"Failed to align a segment at {t1}s: it starts after the end of the audio")
            segments.append(unaligned)
            continue

        characters = [text[i].lower() for i in positions]
        if spaces:
            characters = [c.replace(" ", "|") for c in characters]
        # A character that the model does not know is a wildcard.
        characters = [c if c in dictionary else "*" for c in characters]
        tokens = [dictionary.get(c, -1) for c in "".join(characters)]

        waveform = audio[:, int(t1 * rate):int(t2 * rate)]
        lengths = None
        if waveform.shape[-1] < 400:    # the shortest input of wav2vec2
            lengths = torch.as_tensor([waveform.shape[-1]]).to(device)
            waveform = torch.nn.functional.pad(waveform, (0, 400 - waveform.shape[-1]))
        with torch.inference_mode():
            if model_type == "torchaudio":
                emissions, _ = model(waveform.to(device), lengths=lengths)
            elif model_type == "huggingface":
                emissions = model(waveform.to(device)).logits
            else:
                raise NotImplementedError(f"Align model of type {model_type} not supported.")
            emission = torch.log_softmax(emissions, dim=-1)[0].cpu().detach()

        trellis = get_trellis(emission, tokens, blank_id)
        path = backtrack_beam(trellis, emission, tokens, blank_id, beam_width=2)
        if path is None:
            logger.warning(f"Failed to align a segment at {t1}s: no path through the audio")
            segments.append(unaligned)
            continue

        found = alignment.merge_repeats(path, "".join(characters))
        ratio = (t2 - t1) * waveform.size(0) / (trellis.size(0) - 1)
        times = [None] * len(text)
        for n, i in enumerate(positions):
            times[i] = (round(found[n].start * ratio + t1, 3),
                        round(found[n].end * ratio + t1, 3),
                        round(found[n].score, 3))
        sentences = [_sentence(text, span, times, spaces)
                     for span in _sentence_splitter(language).span_tokenize(text)]
        segments += _merge_sentences(sentences, spaces, interpolate_method)

    return {"segments": segments,
            "word_segments": [word for segment in segments for word in segment["words"]]}


def install() -> bool:
    """Use these versions in whisperx.align. Returns whether the loops are used."""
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
    _install_align(alignment)
    return True


def _install_align(alignment) -> bool:
    current = getattr(alignment, "align", None)
    if current is align:
        return True
    try:
        source = hashlib.sha256(inspect.getsource(current).encode()).hexdigest()
    except (TypeError, OSError):
        source = None
    if source not in KNOWN_ALIGN_SOURCES:
        logger.info("This version of whisperx.align is not known; it is used unchanged")
        return False
    originals.setdefault("align", current)
    alignment.align = align
    return True
