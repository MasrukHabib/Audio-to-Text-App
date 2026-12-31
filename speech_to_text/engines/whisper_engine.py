"""Bengali, with a Whisper model that runs on faster-whisper."""

from functools import lru_cache

from speech_to_text import config
from speech_to_text.engines.base import ModelMissingError, Segment
from speech_to_text.phrases import Phrase, PhraseSegmenter, SileroDetector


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


@lru_cache(maxsize=1)
def load_model():
    from faster_whisper import WhisperModel
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        model = WhisperModel(
            config.WHISPER_MODEL,
            revision=config.WHISPER_REVISION,
            device=config.WHISPER_DEVICE,
            compute_type="int8",
            local_files_only=True,  # Never start a large download in the middle of a recording.
        )
    except LocalEntryNotFoundError as error:
        raise ModelMissingError(
            "The Bengali model is missing. Run: python download_models.py"
        ) from error
    # CTranslate2 stops at half of max_length, which cut long Bengali phrases short.
    model.max_length = 880
    return model
