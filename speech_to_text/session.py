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


@dataclass(frozen=True)
class Snapshot:
    """What the page needs to draw, taken at one moment."""

    segments: tuple[Segment, ...]
    partial: str
    status: str  # "idle", "loading", "listening" or "finishing"
    error: str | None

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
        self._queue: queue.Queue | None = None
        self._converter: PcmConverter | None = None
        self._worker: threading.Thread | None = None

    @property
    def active(self) -> bool:
        with self._lock:
            return self._status != "idle"

    def snapshot(self) -> Snapshot:
        with self._lock:
            return Snapshot(tuple(self._segments), self._partial, self._status, self._error)

    def start(self, make_transcriber: Callable[[], Transcriber]) -> None:
        """Start a recording. The transcriber is made in the worker, as loading is slow."""
        self.stop()
        if self._worker is not None:
            self._worker.join()  # Let the last recording finish, so its text is not lost.
        self._queue = queue.Queue()
        self._converter = PcmConverter()
        with self._lock:
            self._status = "loading"
            self._error = None
        self._worker = threading.Thread(
            target=self._run, args=(make_transcriber, self._queue), daemon=True
        )
        self._worker.start()

    def push(self, frame: av.AudioFrame) -> None:
        if self._queue is not None and self._converter is not None:
            self._queue.put(self._converter.convert(frame))

    def stop(self) -> None:
        """End the recording. Returns at once; the worker still finishes queued audio."""
        audio, self._queue = self._queue, None
        if audio is None:
            return
        with self._lock:
            if self._status != "idle":
                self._status = "finishing"
        audio.put(_END)

    def clear(self) -> None:
        with self._lock:
            self._segments.clear()
            self._partial = ""
            self._error = None
            self._offset = 0.0

    def _run(self, make_transcriber: Callable[[], Transcriber], audio: queue.Queue) -> None:
        received = 0
        try:
            transcriber = make_transcriber()
            with self._lock:
                if self._status == "loading":
                    self._status = "listening"
            ended = False
            while not ended:
                chunks = [audio.get()]
                while not audio.empty():  # Catch up in one step after a slow phrase.
                    chunks.append(audio.get_nowait())
                ended = chunks[-1] is _END
                pcm = b"".join(chunk for chunk in chunks if chunk is not _END)
                received += len(pcm)
                if pcm:
                    self._add(transcriber.feed(pcm), transcriber.partial)
            self._add(transcriber.finish(), "")
        except ModelMissingError as error:
            logger.error("%s", error)
            with self._lock:
                self._error = str(error)
        except Exception:
            logger.exception("Transcription stopped")
            with self._lock:
                self._error = "Something went wrong during transcription. The log has the details."
        finally:
            with self._lock:
                self._partial = ""
                self._status = "idle"
                self._offset += received / BYTES_PER_SECOND

    def _add(self, segments: list[Segment], partial: str) -> None:
        with self._lock:
            self._segments.extend(segment.shifted(self._offset) for segment in segments)
            self._partial = partial
