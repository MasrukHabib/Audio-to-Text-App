"""What every speech engine has in common."""

from dataclasses import dataclass, replace
from typing import Protocol


@dataclass(frozen=True)
class Segment:
    """A finished piece of text and when it was said, in seconds."""

    start: float
    end: float
    text: str

    def shifted(self, seconds: float) -> "Segment":
        return replace(self, start=self.start + seconds, end=self.end + seconds)


class ModelMissingError(Exception):
    """A speech model is not downloaded. The message tells the user what to do."""


class Transcriber(Protocol):
    """Transcribes one stream of 16 kHz mono PCM. Make a new one for each recording."""

    partial: str  # Text that may still change. Show it, but never save it.

    def feed(self, pcm: bytes) -> list[Segment]: ...

    def finish(self) -> list[Segment]: ...
