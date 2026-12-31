"""Cuts a stream of speech into phrases at the pauses, for models that need whole phrases."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from speech_to_text import config
from speech_to_text.audio import SAMPLE_RATE

WINDOW = 512  # Samples per decision (32 ms). Silero VAD is trained on this size.
_CONTEXT = 64  # Samples of the last window that Silero sees again.
_SECONDS = WINDOW / SAMPLE_RATE


@lru_cache(maxsize=1)
def _load_silero():
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1  # The model is tiny. More threads make it slower.
    return onnxruntime.InferenceSession(
        str(config.VAD_MODEL), options, providers=["CPUExecutionProvider"]
    )


class SileroDetector:
    """Gives the probability that a window holds speech, for one audio stream."""

    def __init__(self) -> None:
        self._session = _load_silero()
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(_CONTEXT, dtype=np.float32)

    def __call__(self, window: np.ndarray) -> float:
        audio = np.concatenate([self._context, window])[np.newaxis]
        rate = np.array(SAMPLE_RATE, dtype=np.int64)
        output, self._state = self._session.run(
            None, {"input": audio, "state": self._state, "sr": rate}
        )
        self._context = window[-_CONTEXT:]
        return float(output[0, 0])


@dataclass(frozen=True)
class Phrase:
    start: float  # Seconds from the start of the stream.
    end: float
    samples: np.ndarray  # float32 in [-1, 1]


class PhraseSegmenter:
    """Feed it PCM of any length; it returns each phrase once the speaker pauses."""

    def __init__(
        self,
        speech_probability: Callable[[np.ndarray], float],
        *,
        pause: float = 0.6,
        padding: float = 0.3,
        min_speech: float = 0.2,
        soft_limit: float = 10.0,
        hard_limit: float = 18.0,
    ) -> None:
        self._probability = speech_probability
        self._pause = pause
        self._min_speech = min_speech
        self._soft_limit = soft_limit  # From here on, a short pause is enough.
        self._hard_limit = hard_limit  # The Bengali model was trained on up to 20 seconds.
        self._before: deque[np.ndarray] = deque(maxlen=round(padding / _SECONDS))
        self._rest = b""
        self._windows: list[np.ndarray] = []
        self._position = 0  # Windows seen so far.
        self._speech = 0
        self._silence = 0

    @property
    def current(self) -> np.ndarray | None:
        """The phrase that is still being spoken, up to now."""
        return np.concatenate(self._windows) if self._windows else None

    def feed(self, pcm: bytes) -> list[Phrase]:
        data = self._rest + pcm
        size = WINDOW * 2
        usable = len(data) - len(data) % size
        self._rest = data[usable:]
        phrases = []
        samples = np.frombuffer(data[:usable], dtype=np.int16).astype(np.float32) / 32768
        for window in samples.reshape(-1, WINDOW):
            phrase = self._step(window)
            if phrase:
                phrases.append(phrase)
        return phrases

    def flush(self) -> list[Phrase]:
        """Return the phrase that was still going on when the audio ended."""
        phrase = self._cut() if self._windows else None
        return [phrase] if phrase else []

    def _step(self, window: np.ndarray) -> Phrase | None:
        self._position += 1
        probability = self._probability(window)
        if not self._windows:
            if probability < 0.5:
                self._before.append(window)
                return None
            self._windows = [*self._before, window]
            self._before.clear()
            self._speech, self._silence = 1, 0
            return None

        self._windows.append(window)
        # Lower than the starting level, so a quiet word ending is not taken as a pause.
        if probability >= 0.35:
            self._speech += 1
            self._silence = 0
        else:
            self._silence += 1
        length = len(self._windows) * _SECONDS
        pause = self._pause if length < self._soft_limit else self._pause / 3
        if self._silence * _SECONDS >= pause or length >= self._hard_limit:
            return self._cut()
        return None

    def _cut(self) -> Phrase | None:
        windows, self._windows = self._windows, []
        if self._speech * _SECONDS < self._min_speech:
            return None  # A click or a cough.
        end = self._position * _SECONDS
        return Phrase(end - len(windows) * _SECONDS, end, np.concatenate(windows))
