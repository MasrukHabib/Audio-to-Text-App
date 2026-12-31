"""The speech engines. Both are used the same way: feed audio, collect finished text."""

import json
import threading
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from speech_to_text.audio import SAMPLE_RATE
from speech_to_text.phrases import Phrase, PhraseSegmenter, SileroDetector

VOSK_MODEL = Path("models/vosk-model-small-en-us-0.15")
WHISPER_MODEL = "OmiKhan/bangla-asr-whisper-medium-live-ct2"
# A fixed revision: the model cannot change under us, and no network is needed to load it.
WHISPER_REVISION = "e76c655241603586cc83e12b7a61daaf765e85b5"

LANGUAGES = {"English": "en", "Bengali": "bn"}


@dataclass(frozen=True)
class Segment:
    """A finished piece of text and when it was said, in seconds."""

    start: float
    end: float
    text: str

    def shifted(self, seconds: float) -> "Segment":
        return replace(self, start=self.start + seconds, end=self.end + seconds)


class Transcriber(Protocol):
    """Transcribes one stream of 16 kHz mono PCM. Make a new one for each recording."""

    partial: str  # Text that may still change. Show it, but never save it.

    def feed(self, pcm: bytes) -> list[Segment]: ...

    def finish(self) -> list[Segment]: ...


class VoskTranscriber:
    """English. Vosk works word by word, so there is partial text while you speak."""

    def __init__(self, model) -> None:
        from vosk import KaldiRecognizer

        self._recognizer = KaldiRecognizer(model, SAMPLE_RATE)
        self._recognizer.SetWords(True)
        self.partial = ""

    def feed(self, pcm: bytes) -> list[Segment]:
        segments = []
        # Vosk only looks for the end of a sentence once per call, so keep the calls short.
        step = SAMPLE_RATE // 5 * 2
        for start in range(0, len(pcm), step):
            if self._recognizer.AcceptWaveform(pcm[start : start + step]):
                segments += self._segments(self._recognizer.Result())
        self.partial = json.loads(self._recognizer.PartialResult()).get("partial", "")
        return segments

    def finish(self) -> list[Segment]:
        self.partial = ""
        return self._segments(self._recognizer.FinalResult())

    @staticmethod
    def _segments(result: str) -> list[Segment]:
        data = json.loads(result)
        words = data.get("result")
        if not words or not data.get("text"):
            return []
        return [Segment(words[0]["start"], words[-1]["end"], data["text"])]


class WhisperTranscriber:
    """Bengali. Whisper needs whole phrases, so text appears after each pause."""

    def __init__(self, model, language: str, segmenter: PhraseSegmenter | None = None) -> None:
        self._model = model
        self._language = language
        self._segmenter = segmenter or PhraseSegmenter(SileroDetector())

    @property
    def partial(self) -> str:
        return "…" if self._segmenter.speaking else ""

    def feed(self, pcm: bytes) -> list[Segment]:
        return self._transcribe(self._segmenter.feed(pcm))

    def finish(self) -> list[Segment]:
        return self._transcribe(self._segmenter.flush())

    def _transcribe(self, phrases: list[Phrase]) -> list[Segment]:
        segments = []
        for phrase in phrases:
            parts, _ = self._model.transcribe(
                phrase.samples,
                language=self._language,
                beam_size=1,
                temperature=0.0,
                without_timestamps=True,
                condition_on_previous_text=False,
            )
            text = " ".join(part.text.strip() for part in parts).strip()
            if text:
                segments.append(Segment(phrase.start, phrase.end, text))
        return segments


_loading = threading.Lock()


def load_transcriber(language: str) -> Transcriber:
    """Make a transcriber for "en" or "bn". Models load on first use, then stay in memory."""
    with _loading:  # Two users starting at once must not load the same model twice.
        if language == "en":
            model = _vosk_model()
        elif language == "bn":
            model = _whisper_model()
        else:
            raise ValueError(f"Unknown language: {language}")
    return VoskTranscriber(model) if language == "en" else WhisperTranscriber(model, language)


@lru_cache(maxsize=1)
def _vosk_model():
    from vosk import Model, SetLogLevel

    if not VOSK_MODEL.is_dir():
        raise FileNotFoundError(
            f"The English model is not in {VOSK_MODEL}. Run: python download_models.py"
        )
    SetLogLevel(-1)
    return Model(str(VOSK_MODEL))


@lru_cache(maxsize=1)
def _whisper_model():
    from faster_whisper import WhisperModel

    model = WhisperModel(
        WHISPER_MODEL, revision=WHISPER_REVISION, device="auto", compute_type="int8"
    )
    # CTranslate2 stops at half of max_length, which cut long Bengali phrases short.
    model.max_length = 880
    return model
