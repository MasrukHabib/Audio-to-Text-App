import json
import time
from types import SimpleNamespace

import pytest

from speech_to_text import config
from speech_to_text.engines import (
    ModelMissingError,
    load_transcriber,
    vosk_engine,
    zipformer_engine,
)
from speech_to_text.engines.vosk_engine import VoskTranscriber
from speech_to_text.engines.zipformer_engine import ZipformerTranscriber
from speech_to_text.phrases import PhraseSegmenter
from tests.test_phrases import loud_is_speech, pcm


def test_vosk_result_becomes_a_timed_segment():
    result = {
        "text": "good day",
        "result": [{"start": 1.5, "end": 1.8}, {"start": 1.9, "end": 2.2}],
    }
    (segment,) = VoskTranscriber._segments(json.dumps(result))
    assert (segment.start, segment.end, segment.text) == (1.5, 2.2, "good day")
    assert VoskTranscriber._segments('{"text": ""}') == []


def zipformer(answers):
    """A transcriber whose model gives these answers, and the lengths it was asked about."""
    lengths = []

    class Recognizer:
        def create_stream(self):
            return SimpleNamespace(
                accept_waveform=lambda rate, samples: lengths.append(len(samples) / rate),
                result=SimpleNamespace(text=next(answers)),
            )

        def decode_stream(self, stream):
            pass

    return ZipformerTranscriber(Recognizer(), PhraseSegmenter(loud_is_speech)), lengths


def test_bengali_gets_whole_phrases_and_empty_answers_are_dropped(monkeypatch):
    monkeypatch.setattr(zipformer_engine, "_REFRESH", 1000)  # No partial text in between.
    transcriber, lengths = zipformer(iter([" first ", "", "third"]))
    transcriber._partial_time = time.monotonic()
    segments = []
    for part in ((1, True), (1, False), (2, True), (1, False), (3, True)):
        segments += transcriber.feed(pcm(part))
    segments += transcriber.finish()
    assert [segment.text for segment in segments] == ["first", "third"]
    assert len(lengths) == 3 and min(lengths) > 1


def test_bengali_shows_partial_text_while_speaking(monkeypatch):
    monkeypatch.setattr(zipformer_engine, "_REFRESH", 0)
    transcriber, _ = zipformer(iter(["one", "one two", "one two three"]))
    assert transcriber.feed(pcm((1, True))) == []
    assert transcriber.partial == "one"
    assert transcriber.feed(pcm((1, True))) == []
    assert transcriber.partial == "one two"
    (segment,) = transcriber.feed(pcm((1, False)))
    assert segment.text == "one two three"
    assert transcriber.partial == ""


@pytest.mark.parametrize(
    ("language", "setting", "engine"),
    [("en", "VOSK_MODEL", vosk_engine), ("bn", "BENGALI_MODEL", zipformer_engine)],
)
def test_missing_model_says_what_to_do(monkeypatch, tmp_path, language, setting, engine):
    monkeypatch.setattr(config, setting, tmp_path / "nothing")
    engine.load_model.cache_clear()
    with pytest.raises(ModelMissingError, match="download_models.py"):
        load_transcriber(language)


def test_unknown_language_is_rejected():
    with pytest.raises(ValueError):
        load_transcriber("xx")
