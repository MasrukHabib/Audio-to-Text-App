import json
from types import SimpleNamespace

import pytest

from speech_to_text import config
from speech_to_text.engines import ModelMissingError, load_transcriber, vosk_engine
from speech_to_text.engines.vosk_engine import VoskTranscriber
from speech_to_text.engines.whisper_engine import WhisperTranscriber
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


def test_whisper_gets_whole_phrases_and_empty_answers_are_dropped():
    answers = iter([" first ", "", "third"])
    lengths = []

    class Model:
        def transcribe(self, samples, **options):
            assert options["language"] == "bn"
            lengths.append(len(samples) / 16_000)
            return [SimpleNamespace(text=next(answers))], None

    transcriber = WhisperTranscriber(Model(), "bn", PhraseSegmenter(loud_is_speech))
    audio = pcm((1, True), (1, False), (2, True), (1, False), (3, True))
    segments = []
    for start in range(0, len(audio), 640):
        segments += transcriber.feed(audio[start : start + 640])
    assert transcriber.partial == "…"
    segments += transcriber.finish()
    assert [segment.text for segment in segments] == ["first", "third"]
    assert len(lengths) == 3 and min(lengths) > 1


def test_missing_model_says_what_to_do(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "VOSK_MODEL", tmp_path / "nothing")
    vosk_engine.load_model.cache_clear()
    with pytest.raises(ModelMissingError, match="download_models.py"):
        load_transcriber("en")
    vosk_engine.load_model.cache_clear()


def test_unknown_language_is_rejected():
    with pytest.raises(ValueError):
        load_transcriber("xx")
