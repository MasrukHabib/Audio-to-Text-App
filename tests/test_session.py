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


def test_stop_and_cancel_are_safe_at_any_time():
    recorder = Recorder()
    recorder.stop()
    record(recorder, 0.1)
    recorder.stop()
    recorder.cancel()
    recorder.replace([])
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


class SlowTranscriber(FakeTranscriber):
    """Returns one segment per step and takes its time."""

    def feed(self, pcm):
        time.sleep(0.05)
        return [Segment(0, 1, "step")]

    def finish(self):
        return [Segment(0, 1, "end")]


def test_file_text_appears_while_the_file_is_still_running():
    recorder = Recorder()
    recorder.transcribe(SlowTranscriber, b"\0" * BYTES_PER_SECOND * 60)
    wait_until(lambda: recorder.snapshot().text)
    assert recorder.active
    assert 0 < recorder.snapshot().waiting < 60
    wait_until(lambda: not recorder.active)
    assert recorder.snapshot().waiting == 0
    assert recorder.snapshot().text.endswith("step end")


def test_cancel_drops_the_rest_but_keeps_finished_text():
    recorder = Recorder()
    recorder.transcribe(SlowTranscriber, b"\0" * BYTES_PER_SECOND * 600)
    wait_until(lambda: recorder.snapshot().text)
    recorder.cancel()
    wait_until(lambda: not recorder.active, timeout=1)
    assert recorder.snapshot().text.startswith("step")
    assert not recorder.snapshot().text.endswith("end")
    assert recorder.snapshot().waiting == 0


def test_starting_again_at_once_keeps_the_order():
    recorder = Recorder()
    recorder.transcribe(SlowTranscriber, b"\0" * BYTES_PER_SECOND * 4)
    record(recorder, 1)
    assert recorder.snapshot().text == "step step end 1.0s"
    assert recorder.snapshot().waiting == 0


def test_error_while_recording_shows_at_once():
    def broken():
        raise ModelMissingError("The model is missing")

    recorder = Recorder()
    recorder.start(broken)  # Not stopped: the user is still speaking.
    wait_until(lambda: recorder.snapshot().error == "The model is missing")
    recorder.stop()
    wait_until(lambda: not recorder.active)


def test_recording_after_an_opened_transcript_continues_its_clock():
    recorder = Recorder()
    recorder.replace([Segment(0, 100, "old")])
    record(recorder, 1)
    assert [segment.start for segment in recorder.snapshot().segments] == [0, 100]
