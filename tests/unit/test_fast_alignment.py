"""The faster alignment loops give the same result as those of whisperx."""

import random

import numpy as np
import pytest
import torch

alignment = pytest.importorskip("whisperx.alignment", reason="needs whisperx, not the CI stub")

from app import fast_alignment  # noqa: E402

fast_alignment.install()
get_trellis = fast_alignment.originals["get_trellis"]
backtrack_beam = fast_alignment.originals["backtrack_beam"]


@pytest.mark.parametrize("seed", range(12))
def test_the_paths_are_the_same(seed):
    torch.manual_seed(seed)
    frames, vocabulary = 60 + 25 * seed, 12
    count = [1, 2, 9, 30, frames - 1, frames + 20][seed % 6]
    emission = torch.log_softmax(torch.randn(frames, vocabulary) * 3, dim=-1)
    tokens = torch.randint(1, vocabulary, (count,)).tolist()
    tokens[count // 2] = -1       # a character the model does not know
    for blank in (0, 3):
        old, new = get_trellis(emission, tokens, blank), fast_alignment.get_trellis(emission, tokens, blank)
        assert torch.equal(old, new)
        for width in (2, 5):
            path = backtrack_beam(old, emission, tokens, blank, width)
            other = fast_alignment.backtrack_beam(new, emission, tokens, blank, width)
            assert (path is None) == (other is None)
            if path is not None:
                assert [(p.token_index, p.time_index) for p in path] == [
                    (p.token_index, p.time_index) for p in other]
                assert [p.score for p in path] == pytest.approx([p.score for p in other], abs=1e-6)


TEXTS = {
    "en": [" Hello there. How are you?  I am fine, thanks...", "Dr. Smith paid 25 dollars at 10:30!", " a", "...",
           " No. No. No. No.", "One  two   three. ", "Caf\u00e9 \u20ac5\nnew line. End", "", "   "],
    "de": [" Guten Tag, z. B. am 3. Mai. \u00c4rger? Nein!", "100 % sicher."],
    "nl": ["Goedemorgen allemaal. Dr. Jansen komt om 10:30 uur! Ja, hoor... Prima. "],
    "ja": ["\u4eca\u65e5\u306f\u3044\u3044\u5929\u6c17\u3002 OK\u3001\u308f\u304b\u308a\u307e\u3057\u305f\uff01 \u306f\u3044. \u3044\u3044\u3048. "],
}


class RandomModel(torch.nn.Module):
    """Emissions that depend only on the audio of the segment."""

    def __init__(self, kind, vocabulary):
        super().__init__()
        self.kind, self.vocabulary = kind, vocabulary

    def forward(self, waveform, lengths=None):
        frames = max(waveform.shape[-1] // 320, 1)
        generator = torch.Generator().manual_seed(int(waveform.abs().sum() * 1000) % 2**31)
        logits = torch.randn(1, frames, self.vocabulary, generator=generator) * 3
        if self.kind == "torchaudio":
            return logits, lengths
        return type("Output", (), {"logits": logits})()


@pytest.mark.parametrize("kind", ["torchaudio", "huggingface"])
@pytest.mark.parametrize("language", sorted(TEXTS))
def test_the_aligned_transcripts_are_the_same(language, kind):
    rng = random.Random(language + kind)
    letters = sorted(set("".join(TEXTS[language]).lower()) - set(" \n0123456789"))[::2]
    dictionary = {c: n for n, c in enumerate(["|", "[pad]", *letters])}
    metadata = {"language": language, "dictionary": dictionary, "type": kind}
    audio = np.random.default_rng(1).normal(0, 0.1, 16000 * 60).astype(np.float32)
    transcript = []
    for n in range(60):
        start = rng.uniform(0, 58)
        length = rng.choice([0.01, 0.3, 2, 8, 20])
        text = " ".join(rng.choices(TEXTS[language], k=rng.choice([1, 1, 3])))
        transcript.append({"start": round(start, 3), "end": round(min(start + length, 60), 3), "text": text})
    transcript.append({"start": 61.0, "end": 62.0, "text": "After the end."})

    model = RandomModel(kind, len(dictionary))
    old = fast_alignment.originals["align"](transcript, model, metadata, audio, "cpu")
    new = fast_alignment.align(transcript, model, metadata, audio, "cpu")
    assert sum(len(s["words"]) for s in old["segments"]) > 100
    assert new == old


@pytest.mark.parametrize("language, text", [("en", "Yes. No. Maybe so."), ("ja", "\u306f\u3044. \u3044\u3044\u3048. OK")])
def test_sentences_with_the_same_times_are_merged_the_same(monkeypatch, language, text):
    merge_repeats = alignment.merge_repeats

    def same_times(path, transcript):
        return [alignment.Segment(s.label, 5, 9, s.score) for s in merge_repeats(path, transcript)]

    monkeypatch.setattr(alignment, "merge_repeats", same_times)
    metadata = {"language": language, "type": "torchaudio",
                "dictionary": {c: n for n, c in enumerate(["[pad]", "|", *sorted(set(text.lower()) - {" "})])}}
    args = ([{"start": 1.0, "end": 9.0, "text": text}], RandomModel("torchaudio", len(metadata["dictionary"])),
            metadata, np.full(16000 * 10, 0.1, dtype=np.float32), "cpu")
    old, new = fast_alignment.originals["align"](*args), fast_alignment.align(*args)
    assert len(old["segments"]) == 1 and len(old["word_segments"]) >= 3
    assert new == old


def test_an_unknown_whisperx_align_is_not_replaced(monkeypatch):
    original = fast_alignment.originals["align"]
    monkeypatch.setattr(alignment, "align", original)
    monkeypatch.setattr(fast_alignment, "KNOWN_ALIGN_SOURCES", set())
    assert fast_alignment.install()
    assert alignment.align is original


def test_whisperx_uses_the_faster_loops():
    assert alignment.align is fast_alignment.align
    assert alignment.get_trellis is fast_alignment.get_trellis
    assert alignment.backtrack_beam is fast_alignment.backtrack_beam
