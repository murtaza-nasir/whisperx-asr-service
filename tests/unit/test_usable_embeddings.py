"""Speakers without enough speech have no usable embedding."""

import pytest

from test_model_selection import fresh  # noqa: F401  (fixture)


@pytest.mark.parametrize("vector", [
    [float("nan")] * 3, [0.0] * 3, [float("inf"), 1.0, 0.0]])
def test_unusable_embeddings_are_left_out(fresh, vector):
    p = fresh()
    good = [0.0, 0.5, -0.5]
    assert p.usable_embeddings({"SPEAKER_00": good, "SPEAKER_01": vector}) == {"SPEAKER_00": good}
    assert p.usable_embeddings({"SPEAKER_01": vector}) == {}


def test_no_embeddings_stay_none(fresh):
    assert fresh().usable_embeddings(None) is None
