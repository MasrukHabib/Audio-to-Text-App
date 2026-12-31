import time

import pytest

from speech_to_text.audio import BYTES_PER_SECOND
from speech_to_text.engines import ModelMissingError, Segment
from speech_to_text.session import Recorder
from tests.helpers import browser_frames


class FakeTranscriber:
    """Reports how much audio it heard, once, when the recording ends."""

    def __init__(self):
        self.partial = ""
        self.received = 0

    def feed(self, pcm):
        self.received += len(pcm)
        self.partial = "still changing"
        return []

    def finish(self):
        return [Segment(0.0, 1.0, f"{self.received / BYTES_PER_SECOND:.1f}s")]


def wait_until(condition, timeout=5):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "Timed out"
        time.sleep(0.01)


def record(recorder, seconds, make=FakeTranscriber):
    recorder.start(make)
    for frame in browser_frames(440, seconds):
        recorder.push(frame)
    recorder.stop()
    wait_until(lambda: not recorder.active)


def test_all_audio_reaches_the_transcriber_even_while_it_loads():
    def slow():
        time.sleep(0.3)
        return FakeTranscriber()

    recorder = Recorder()
    record(recorder, 2, slow)
    assert recorder.snapshot().text == "2.0s"


def test_partial_text_is_shown_but_never_saved():
    recorder = Recorder()
    recorder.start(FakeTranscriber)
    for frame in browser_frames(440, 0.5):
        recorder.push(frame)
    wait_until(lambda: recorder.snapshot().partial == "still changing")
    assert recorder.snapshot().text == ""
    recorder.stop()
    wait_until(lambda: not recorder.active)
    assert recorder.snapshot().partial == ""
    assert "still changing" not in recorder.snapshot().text


def test_second_recording_continues_the_transcript_and_the_clock():
    recorder = Recorder()
    record(recorder, 2)
    record(recorder, 1)
    first, second = recorder.snapshot().segments
    assert (first.text, second.text) == ("2.0s", "1.0s")
    assert first.start == 0
    assert second.start == pytest.approx(2, abs=0.05)


def test_failure_is_reported_and_the_next_recording_works():
    def broken():
        raise ModelMissingError("The model is missing")

    recorder = Recorder()
    record(recorder, 0.1, broken)
    assert recorder.snapshot().error == "The model is missing"
    record(recorder, 1)
    assert recorder.snapshot().error is None
    assert recorder.snapshot().text == "1.0s"


def test_stop_and_clear_are_safe_at_any_time():
    recorder = Recorder()
    recorder.stop()
    record(recorder, 0.1)
    recorder.stop()
    recorder.clear()
    assert recorder.snapshot().segments == ()
    assert not recorder.active


def test_unexpected_failure_hides_internals_and_keeps_earlier_text():
    class Failing(FakeTranscriber):
        def finish(self):
            raise RuntimeError("secret detail")

    recorder = Recorder()
    record(recorder, 1)
    record(recorder, 1, Failing)
    assert recorder.snapshot().text == "1.0s"
    assert "went wrong" in recorder.snapshot().error
    assert "secret" not in recorder.snapshot().error
