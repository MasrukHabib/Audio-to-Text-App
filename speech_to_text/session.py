"""A live recording: takes audio from the browser, transcribes it in the background."""

import logging
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass

import av

from speech_to_text.audio import BYTES_PER_SECOND, PcmConverter
from speech_to_text.engines import ModelMissingError, Segment, Transcriber

logger = logging.getLogger(__name__)

_END = None
_MAX_STEP = 2 * BYTES_PER_SECOND  # Keep steps short, so text appears while a file runs.


@dataclass(frozen=True)
class Snapshot:
    """What the page needs to draw, taken at one moment."""

    segments: tuple[Segment, ...]
    partial: str
    status: str  # "idle", "loading", "listening" or "finishing"
    error: str | None
    waiting: float  # Seconds of audio that are not transcribed yet.

    @property
    def text(self) -> str:
        return " ".join(segment.text for segment in self.segments)


class Recorder:
    """Holds one user's transcript and the worker thread that adds to it.

    Three threads use this object: the page reads `snapshot`, the audio thread calls
    `push` and `stop`, and the worker does the slow work. `push` only puts audio in a
    queue, because the audio thread must never wait for a model.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._segments: list[Segment] = []
        self._partial = ""
        self._status = "idle"
        self._error: str | None = None
        self._offset = 0.0  # Where the current recording starts in the transcript.
        self._waiting = 0  # Bytes in the queue.
        self._cancelled = threading.Event()
        self._queue: queue.Queue | None = None
        self._converter: PcmConverter | None = None
        self._worker: threading.Thread | None = None

    @property
    def active(self) -> bool:
        with self._lock:
            return self._status != "idle"

    def snapshot(self) -> Snapshot:
        with self._lock:
            return Snapshot(
                tuple(self._segments),
                self._partial,
                self._status,
                self._error,
                self._waiting / BYTES_PER_SECOND,
            )

    def start(self, make_transcriber: Callable[[], Transcriber]) -> None:
        """Start a recording. The transcriber is made in the worker, as loading is slow."""
        self.stop()
        self._queue = queue.Queue()
        self._converter = PcmConverter()
        self._cancelled = threading.Event()
        with self._lock:
            self._status = "loading"
            self._error = None
            worker = threading.Thread(
                target=self._run,
                args=(make_transcriber, self._queue, self._cancelled, self._worker),
                daemon=True,
            )
            self._worker = worker
        worker.start()

    def push(self, frame: av.AudioFrame) -> None:
        if self._queue is not None and self._converter is not None:
            self._put(self._queue, self._converter.convert(frame))

    def stop(self) -> None:
        """End the recording. Returns at once; the worker still finishes queued audio."""
        audio, self._queue = self._queue, None
        if audio is None:
            return
        with self._lock:
            if self._status != "idle":
                self._status = "finishing"
        audio.put(_END)

    def transcribe(self, make_transcriber: Callable[[], Transcriber], pcm: bytes) -> None:
        """Transcribe a whole file in the background, as if it was spoken very fast."""
        self.start(make_transcriber)
        for start in range(0, len(pcm), BYTES_PER_SECOND):
            self._put(self._queue, pcm[start : start + BYTES_PER_SECOND])
        self.stop()

    def cancel(self) -> None:
        """Stop now and drop audio that is still waiting. Finished text stays."""
        self._cancelled.set()
        self.stop()

    def replace(self, segments: list[Segment]) -> None:
        """Show another transcript. New recordings continue after its end."""
        with self._lock:
            self._segments = list(segments)
            self._partial = ""
            self._error = None
            self._offset = segments[-1].end if segments else 0.0

    def _put(self, audio: queue.Queue, pcm: bytes) -> None:
        self._change_waiting(len(pcm))
        audio.put(pcm)

    def _run(
        self,
        make_transcriber: Callable[[], Transcriber],
        audio: queue.Queue,
        cancelled: threading.Event,
        previous: threading.Thread | None,
    ) -> None:
        if previous is not None:
            previous.join()  # Let the last recording finish, so the text stays in order.
        received = 0
        ended = False
        error_text = None
        try:
            transcriber = make_transcriber()
            with self._lock:
                if self._status == "loading":
                    self._status = "listening"
            while not ended and not cancelled.is_set():
                pcm = b""
                while not ended and (not pcm or (len(pcm) < _MAX_STEP and not audio.empty())):
                    chunk = audio.get()
                    ended = chunk is _END
                    pcm += chunk or b""
                received += len(pcm)
                if pcm:
                    try:
                        self._add(transcriber.feed(pcm), transcriber.partial)
                    finally:
                        self._change_waiting(-len(pcm))
            if not cancelled.is_set():
                self._add(transcriber.finish(), "")
        except ModelMissingError as error:
            logger.error("%s", error)
            error_text = str(error)
        except Exception:
            logger.exception("Transcription stopped")
            error_text = "Something went wrong during transcription. The log has the details."
        with self._lock:
            self._partial = ""
            if self._worker is threading.current_thread():
                self._error = error_text
        while not ended:  # After an error or a cancel, wait until the recording is ended.
            chunk = audio.get()
            ended = chunk is _END
            self._change_waiting(-len(chunk or b""))
        with self._lock:
            self._offset += received / BYTES_PER_SECOND
            if self._worker is threading.current_thread():  # No newer recording has started.
                self._status = "idle"

    def _change_waiting(self, size: int) -> None:
        with self._lock:
            self._waiting += size

    def _add(self, segments: list[Segment], partial: str) -> None:
        with self._lock:
            self._segments.extend(segment.shifted(self._offset) for segment in segments)
            self._partial = partial
