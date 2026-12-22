"""The faster alignment loops give the same result as those of whisperx."""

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


def test_whisperx_uses_the_faster_loops():
    assert alignment.get_trellis is fast_alignment.get_trellis
    assert alignment.backtrack_beam is fast_alignment.backtrack_beam
