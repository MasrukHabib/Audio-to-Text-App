import av
import numpy as np

from speech_to_text.audio import SAMPLE_RATE


def browser_frames(tone: float, seconds: float, rate: int = 48_000):
    """Frames as aiortc delivers them: 20 ms, 48 kHz, interleaved stereo."""
    time = np.arange(int(rate * seconds)) / rate
    mono = (8000 * np.sin(2 * np.pi * tone * time)).astype(np.int16)
    size = rate // 50
    for start in range(0, len(mono), size):
        stereo = np.repeat(mono[start : start + size], 2)[np.newaxis]
        frame = av.AudioFrame.from_ndarray(stereo, format="s16", layout="stereo")
        frame.sample_rate = rate
        frame.pts = start
        yield frame


def loudest_frequency(pcm: bytes) -> float:
    samples = np.frombuffer(pcm, dtype=np.int16)
    return np.abs(np.fft.rfft(samples)).argmax() * SAMPLE_RATE / len(samples)
