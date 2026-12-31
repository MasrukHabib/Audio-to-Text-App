import numpy as np
import pytest

from speech_to_text.audio import SAMPLE_RATE
from speech_to_text.phrases import PhraseSegmenter


def loud_is_speech(window):
    return 1.0 if np.abs(window).max() > 0.1 else 0.0


def pcm(*parts):
    """Build audio from (seconds, is_speech) pairs."""
    return b"".join(
        np.full(int(SAMPLE_RATE * seconds), 8000 if speech else 0, dtype=np.int16).tobytes()
        for seconds, speech in parts
    )


def split(audio, chunk=640):
    segmenter = PhraseSegmenter(loud_is_speech)
    phrases = []
    for start in range(0, len(audio), chunk):
        phrases += segmenter.feed(audio[start : start + chunk])
    return phrases + segmenter.flush()


def test_pause_separates_phrases_and_keeps_their_times():
    phrases = split(pcm((1, False), (2, True), (1, False), (1.5, True), (1, False)))
    assert len(phrases) == 2
    assert phrases[0].start == pytest.approx(0.7, abs=0.05)  # Speech at 1.0, less the padding.
    assert phrases[1].start == pytest.approx(3.7, abs=0.05)
    assert phrases[0].end < phrases[1].start


def test_short_gap_does_not_split_a_phrase():
    assert len(split(pcm((1, True), (0.3, False), (1, True), (1, False)))) == 1


def test_silence_and_clicks_give_nothing():
    assert split(pcm((3, False), (0.05, True), (3, False))) == []


def test_speech_without_pauses_is_cut_before_the_models_limit():
    phrases = split(pcm((60, True)))
    assert len(phrases) >= 2
    assert all(phrase.end - phrase.start < 20 for phrase in phrases)
    assert sum(len(phrase.samples) for phrase in phrases) == pytest.approx(
        60 * SAMPLE_RATE, abs=512
    )


def test_speech_at_the_very_end_is_kept():
    assert len(split(pcm((1, False), (1, True)))) == 1


@pytest.mark.parametrize("chunk", [2, 640, 100_000])
def test_result_does_not_depend_on_chunk_size(chunk):
    audio = pcm((0.5, False), (1, True), (1, False), (1, True))
    assert [(p.start, p.end) for p in split(audio, chunk)] == [
        (p.start, p.end) for p in split(audio)
    ]
