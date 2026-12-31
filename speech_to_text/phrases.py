"""Cuts a stream of speech into phrases at the pauses, for models that need whole phrases."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from speech_to_text.audio import SAMPLE_RATE

WINDOW = 512  # Samples per decision (32 ms). Silero VAD is trained on this size.
_CONTEXT = 64  # Samples of the last window that Silero sees again.
_SECONDS = WINDOW / SAMPLE_RATE


class SileroDetector:
    """Gives the probability that a window holds speech, for one audio stream.

    faster-whisper ships the Silero model but only offers it for whole files. This
    keeps the model's memory between calls, so it works on live audio.
    """

    def __init__(self) -> None:
        from faster_whisper.vad import get_vad_model

        self._session = get_vad_model().session
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(_CONTEXT, dtype=np.float32)

    def __call__(self, window: np.ndarray) -> float:
        batch = np.concatenate([self._context, window])[np.newaxis]
        output, self._h, self._c = self._session.run(
            None, {"input": batch, "h": self._h, "c": self._c}
        )
        self._context = window[-_CONTEXT:]
        return float(np.ravel(output)[0])


@dataclass(frozen=True)
class Phrase:
    start: float  # Seconds from the start of the stream.
    end: float
    samples: np.ndarray  # float32 in [-1, 1], as Whisper expects.


class PhraseSegmenter:
    """Feed it PCM of any length; it returns each phrase once the speaker pauses."""

    def __init__(
        self,
        speech_probability: Callable[[np.ndarray], float],
        *,
        pause: float = 0.6,
        padding: float = 0.3,
        min_speech: float = 0.2,
        soft_limit: float = 12.0,
        hard_limit: float = 25.0,
    ) -> None:
        self._probability = speech_probability
        self._pause = pause
        self._min_speech = min_speech
        self._soft_limit = soft_limit  # From here on, a short pause is enough.
        self._hard_limit = hard_limit  # Whisper sees at most 30 seconds at once.
        self._before: deque[np.ndarray] = deque(maxlen=round(padding / _SECONDS))
        self._rest = b""
        self._windows: list[np.ndarray] = []
        self._position = 0  # Windows seen so far.
        self._speech = 0
        self._silence = 0

    @property
    def speaking(self) -> bool:
        return bool(self._windows)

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
