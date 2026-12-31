"""Runs the real models on real speech. Skipped when the models are not downloaded."""

from pathlib import Path

import pytest

from speech_to_text import config
from speech_to_text.audio import decode_file
from speech_to_text.engines import load_transcriber

SAMPLES = Path(__file__).parent.parent / "website" / "samples"


@pytest.mark.parametrize(
    ("language", "model", "expected"),
    [
        ("en", config.VOSK_MODEL, "slow communication channels styles in the west"),
        ("bn", config.BENGALI_MODEL, "এই ভেবে যে যখন নতুন কিছু আসে তখন"),
    ],
)
def test_real_speech(language, model, expected):
    if not model.is_dir():
        pytest.skip("Run: python download_models.py")
    pcm = decode_file(str(SAMPLES / f"{language}.mp3"))
    transcriber = load_transcriber(language)
    segments, partials = [], set()
    for start in range(0, len(pcm), 6400):  # 0.2 seconds, much like a live microphone.
        segments += transcriber.feed(pcm[start : start + 6400])
        partials.add(transcriber.partial)
    segments += transcriber.finish()
    assert expected in " ".join(segment.text for segment in segments)
    assert len(partials) > 1  # Text was shown before the sentence ended.
