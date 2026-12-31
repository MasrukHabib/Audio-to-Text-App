import io
import wave

import pytest

from speech_to_text.audio import BYTES_PER_SECOND, AudioDecodeError, PcmConverter, decode_file
from tests.helpers import browser_frames, loudest_frequency


def test_browser_audio_keeps_its_speed_and_pitch():
    converter = PcmConverter()
    pcm = b"".join(converter.convert(frame) for frame in browser_frames(440, seconds=2))
    pcm += converter.convert(None)
    assert len(pcm) / BYTES_PER_SECOND == pytest.approx(2, abs=0.01)
    assert loudest_frequency(pcm) == pytest.approx(440, abs=1)


def test_file_is_decoded_to_16khz_mono():
    file = io.BytesIO()
    with wave.open(file, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(48_000)
        for frame in browser_frames(300, seconds=1):
            wav.writeframes(frame.to_ndarray().tobytes())
    file.seek(0)
    pcm = decode_file(file)
    assert len(pcm) / BYTES_PER_SECOND == pytest.approx(1, abs=0.01)
    assert loudest_frequency(pcm) == pytest.approx(300, abs=2)


@pytest.mark.parametrize("content", [b"", b"this is not audio" * 50])
def test_file_that_is_not_audio_is_rejected(content):
    with pytest.raises(AudioDecodeError):
        decode_file(io.BytesIO(content))
