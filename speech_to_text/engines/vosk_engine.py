"""English, with Vosk."""

import json
from functools import lru_cache

from speech_to_text import config
from speech_to_text.audio import SAMPLE_RATE
from speech_to_text.engines.base import ModelMissingError, Segment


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


@lru_cache(maxsize=1)
def load_model():
    from vosk import Model, SetLogLevel

    if not config.VOSK_MODEL.is_dir():
        raise ModelMissingError("The English model is missing. Run: python download_models.py")
    SetLogLevel(-1)
    return Model(str(config.VOSK_MODEL))
