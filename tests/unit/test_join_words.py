"""Spaces between the words of a segment that is rebuilt after diarization."""

import pytest

from app.qwen3_backend import _join_words


@pytest.mark.parametrize("words, text", [
    (list("おはようございます。"), "おはようございます。"),
    (list("コーヒーを飲みます"), "コーヒーを飲みます"),
    (list("你好，世界。"), "你好，世界。"),
    (["今日", "は", "Speakr", "を"], "今日はSpeakrを"),
    (["안녕하세요", "여러분"], "안녕하세요 여러분"),
    (["hello", "world."], "hello world."),
])
def test_words_are_joined_as_the_language_is_written(words, text):
    assert _join_words([{"word": word} for word in words]) == text
