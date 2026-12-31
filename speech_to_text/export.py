"""Turns a transcript into files people can use."""

from collections.abc import Iterable

from speech_to_text.engines import Segment

_MAX_CUE_WORDS = 12


def to_text(segments: Iterable[Segment]) -> str:
    return "\n".join(segment.text for segment in segments) + "\n"


def to_srt(segments: Iterable[Segment]) -> str:
    """Subtitles. Long segments are split so that they fit on a screen."""
    cues = [cue for segment in segments for cue in _split(segment)]
    return "\n".join(
        f"{number}\n{_timestamp(cue.start)} --> {_timestamp(cue.end)}\n{cue.text}\n"
        for number, cue in enumerate(cues, start=1)
    )


def _split(segment: Segment) -> list[Segment]:
    words = segment.text.split()
    if len(words) <= _MAX_CUE_WORDS:
        return [segment]
    # The engines give no times inside a segment that fit all languages, so share the time
    # by the number of words. That is close enough for subtitles.
    per_word = (segment.end - segment.start) / len(words)
    return [
        Segment(
            segment.start + first * per_word,
            segment.start + min(first + _MAX_CUE_WORDS, len(words)) * per_word,
            " ".join(words[first : first + _MAX_CUE_WORDS]),
        )
        for first in range(0, len(words), _MAX_CUE_WORDS)
    ]


def _timestamp(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, rest = divmod(milliseconds, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    whole, milliseconds = divmod(rest, 1000)
    return f"{hours:02}:{minutes:02}:{whole:02},{milliseconds:03}"
