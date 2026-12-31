"""Audio conversion. Everything downstream expects 16 kHz, mono, 16-bit PCM."""

from typing import BinaryIO

import av

SAMPLE_RATE = 16_000
BYTES_PER_SECOND = SAMPLE_RATE * 2


class AudioDecodeError(Exception):
    """The file is not audio that can be read."""


class PcmConverter:
    """Converts a stream of audio frames of any rate or layout to 16 kHz mono PCM.

    Browsers send 48 kHz stereo over WebRTC. The resampler keeps its filter state
    between frames, so there are no clicks at the frame borders.
    """

    def __init__(self) -> None:
        self._resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)

    def convert(self, frame: av.AudioFrame | None) -> bytes:
        """Convert one frame. Pass None at the end to get the last few samples."""
        return b"".join(f.to_ndarray().tobytes() for f in self._resampler.resample(frame))


def decode_file(source: BinaryIO | str) -> bytes:
    """Read an audio or video file (WAV, MP3, M4A, OGG, ...) as 16 kHz mono PCM."""
    converter = PcmConverter()
    chunks = []
    try:
        with av.open(source, mode="r") as container:
            if not container.streams.audio:
                raise AudioDecodeError("This file has no audio track.")
            for frame in container.decode(audio=0):
                frame.pts = None  # Broken timestamps in a file must not stop the resampler.
                chunks.append(converter.convert(frame))
    except av.FFmpegError as error:
        raise AudioDecodeError("This file could not be read as audio.") from error
    if chunks:
        chunks.append(converter.convert(None))
    pcm = b"".join(chunks)
    if not pcm:
        raise AudioDecodeError("This file has no audio in it.")
    return pcm
