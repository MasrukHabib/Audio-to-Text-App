"""Bengali, with a Zipformer model that runs on sherpa-onnx."""

import time
from functools import lru_cache

import numpy as np

from speech_to_text import config
from speech_to_text.audio import SAMPLE_RATE
from speech_to_text.engines.base import ModelMissingError, Segment
from speech_to_text.phrases import Phrase, PhraseSegmenter, SileroDetector

_REFRESH = 0.7  # Seconds between two looks at a phrase that is still being spoken.


class ZipformerTranscriber:
    """Bengali. The model needs whole phrases, so a phrase is final once you pause.

    It is fast enough to transcribe the phrase again and again while you speak. That
    gives the partial text.
    """

    def __init__(self, recognizer, segmenter: PhraseSegmenter | None = None) -> None:
        self._recognizer = recognizer
        self._segmenter = segmenter or PhraseSegmenter(SileroDetector())
        self._partial_time = 0.0
        self.partial = ""

    def feed(self, pcm: bytes) -> list[Segment]:
        segments = self._transcribe(self._segmenter.feed(pcm))
        speech = self._segmenter.current
        if speech is None:
            self.partial = ""
        elif segments or time.monotonic() - self._partial_time >= _REFRESH:
            self.partial = self._decode(speech)
            self._partial_time = time.monotonic()
        return segments

    def finish(self) -> list[Segment]:
        self.partial = ""
        return self._transcribe(self._segmenter.flush())

    def _transcribe(self, phrases: list[Phrase]) -> list[Segment]:
        texts = [(phrase, self._decode(phrase.samples)) for phrase in phrases]
        return [Segment(phrase.start, phrase.end, text) for phrase, text in texts if text]

    def _decode(self, samples: np.ndarray) -> str:
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self._recognizer.decode_stream(stream)
        return stream.result.text.strip()


@lru_cache(maxsize=1)
def load_model():
    from sherpa_onnx import OfflineRecognizer

    folder = config.BENGALI_MODEL
    if not (folder / "encoder.onnx").is_file() or not config.VAD_MODEL.is_file():
        raise ModelMissingError("The Bengali model is missing. Run: python download_models.py")
    return OfflineRecognizer.from_transducer(
        encoder=str(folder / "encoder.onnx"),
        decoder=str(folder / "decoder.onnx"),
        joiner=str(folder / "joiner.onnx"),
        tokens=str(folder / "tokens.txt"),
        num_threads=2,
    )
