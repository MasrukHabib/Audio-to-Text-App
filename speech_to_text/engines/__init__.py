"""The speech engines. All are used the same way: feed audio, collect finished text."""

import logging
import threading
import time

from speech_to_text.engines import vosk_engine, whisper_engine
from speech_to_text.engines.base import ModelMissingError, Segment, Transcriber

__all__ = [
    "LANGUAGES",
    "ModelMissingError",
    "Segment",
    "Transcriber",
    "load_transcriber",
    "preload",
]

LANGUAGES = {"English": "en", "Bengali": "bn"}

logger = logging.getLogger(__name__)
_loading = threading.Lock()
_loaded: set[str] = set()


def load_transcriber(language: str) -> Transcriber:
    """Make a transcriber for "en" or "bn". Models load on first use, then stay in memory.

    The model is shared, but each transcriber has its own state, so users never mix.
    """
    model = _load_model(language)
    if language == "en":
        return vosk_engine.VoskTranscriber(model)
    return whisper_engine.WhisperTranscriber(model, language)


def preload(language: str) -> None:
    """Start loading a model in the background. Errors show up when recording starts."""

    def load() -> None:
        try:
            _load_model(language)
        except ModelMissingError as error:
            logger.warning("%s", error)

    if language not in _loaded:
        threading.Thread(target=load, daemon=True).start()


def _load_model(language: str):
    if language not in LANGUAGES.values():
        raise ValueError(f"Unknown language: {language}")
    engine = vosk_engine if language == "en" else whisper_engine
    with _loading:  # Two users starting at once must not load the same model twice.
        started = time.monotonic()
        model = engine.load_model()
        if language not in _loaded:
            logger.info("Model for %r ready in %.1f s", language, time.monotonic() - started)
            _loaded.add(language)
    return model
