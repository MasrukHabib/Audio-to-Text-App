import logging
from datetime import datetime
from functools import partial

import streamlit as st
from streamlit_webrtc import AudioProcessorBase, WebRtcMode, webrtc_streamer

from speech_to_text import config, llm
from speech_to_text.audio import AudioDecodeError, decode_file
from speech_to_text.engines import LANGUAGES, load_transcriber, preload
from speech_to_text.export import to_srt, to_text
from speech_to_text.history import History
from speech_to_text.session import Recorder

logging.basicConfig(
    level=config.LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

# These log every network address and audio frame.
for noisy in ("streamlit_webrtc", "aioice", "faster_whisper"):
    logging.getLogger(noisy).setLevel(logging.ERROR)

LANGUAGE_NAMES = {code: name for name, code in LANGUAGES.items()}
STATUS = {
    "loading": "Loading the speech model. You can already speak.",
    "listening": "🎤 Listening…",
    "finishing": "Finishing the last words…",
}


class MicrophoneProcessor(AudioProcessorBase):
    """Hands audio to the recorder. Runs outside Streamlit, so it must not use `st`."""

    def __init__(self, recorder: Recorder, language: str) -> None:
        self._recorder = recorder
        recorder.start(partial(load_transcriber, language))

    async def recv_queued(self, frames):
        for frame in frames:
            self._recorder.push(frame)
        return []  # Nothing is played back.

    def on_ended(self) -> None:
        self._recorder.stop()


st.set_page_config(page_title="Audio to Text", page_icon="🎙️", layout="centered")
st.title("🎙️ Audio to Text")
st.caption("English and Bengali. Your audio stays on this computer.")

# The recorder lives in the session, as the rest of this script runs again on every click.
recorder: Recorder = st.session_state.setdefault("recorder", Recorder())
history = History(config.HISTORY_DB)

with st.sidebar:
    language_name = st.selectbox(
        "Language", list(LANGUAGES), disabled=recorder.active, help="Stop recording to change this."
    )
    language = LANGUAGES[language_name]

preload(language)  # In the background, so the first words come sooner.

# streamlit-webrtc hangs up when it was not drawn for a few script runs, as it takes that
# for a visit to another page. The transcript below refreshes without drawing it, and this
# app has only one page, so switch that check off. It has no public setting (0.79.1).
if "microphone" in st.session_state:
    st.session_state["microphone"]._last_rendered_run_count = None

microphone_tab, file_tab = st.tabs(["Microphone", "Audio file"])
with microphone_tab:
    # Keep this out of any fragment: redrawing it on a timer can reload its frame in the
    # browser while the connection is being made, which ends the recording.
    webrtc_streamer(
        key="microphone",
        mode=WebRtcMode.SENDONLY,
        audio_processor_factory=partial(MicrophoneProcessor, recorder, language),
        media_stream_constraints={"video": False, "audio": True},
        rtc_configuration={"iceServers": [{"urls": url} for url in config.ICE_SERVERS]},
    )

page_shows_active = recorder.active

with file_tab:
    file = st.file_uploader(
        "Audio or video file",
        type=["wav", "mp3", "m4a", "ogg", "opus", "flac", "aac", "webm", "mp4"],
        disabled=page_shows_active,
    )
    if st.button("Transcribe file", type="primary", disabled=page_shows_active or not file):
        try:
            recorder.transcribe(partial(load_transcriber, language), decode_file(file))
            st.rerun()
        except AudioDecodeError as error:
            st.error(str(error))


@st.fragment(run_every=0.3 if page_shows_active else None)
def show_transcript() -> None:
    now = recorder.snapshot()
    if now.error:
        st.error(now.error)
    elif now.status == "finishing" and now.waiting >= 1:
        left, right = st.columns([4, 1])
        left.info(f"Transcribing… {now.waiting:.0f} seconds of audio left.")
        right.button("Cancel", on_click=recorder.cancel, width="stretch")
    elif now.status in STATUS:
        st.info(STATUS[now.status])
    with st.container(border=True, height=300):
        if now.text:
            st.text(now.text)
        if now.partial:
            st.caption(now.partial)
        if not now.text and not now.partial:
            st.caption("Press START and speak. Your text appears here.")
    if page_shows_active and now.status == "idle":
        st.rerun()  # The recording is over: turn the rest of the page back on.


show_transcript()

transcript = recorder.snapshot()
locked = page_shows_active or not transcript.text
name = f"transcript-{datetime.now():%Y-%m-%d-%H%M}"
save, text_file, subtitles, clear = st.columns(4)
if save.button("Save", icon="💾", disabled=locked, width="stretch"):
    history.save(transcript.segments, language)
    st.toast("Saved. Find it in the sidebar.")
text_file.download_button(
    "Text", to_text(transcript.segments), f"{name}.txt", disabled=locked, width="stretch"
)
subtitles.download_button(
    "Subtitles", to_srt(transcript.segments), f"{name}.srt", disabled=locked, width="stretch"
)
if clear.button("Clear", disabled=locked, width="stretch"):
    recorder.replace([])
    st.session_state.pop("answer", None)
    st.rerun()


@st.cache_data(ttl=30, show_spinner="Looking for Ollama…")
def ollama_models() -> list[str]:
    return llm.list_models()


if st.toggle("Work on the text with a local AI model (Ollama)"):
    try:
        models = ollama_models()
        if not models:
            st.warning("Ollama has no models yet. Run: ollama pull gemma3")
        else:
            left, right = st.columns(2)
            task = left.selectbox("Task", [*llm.TASKS, "My own instruction"])
            model = right.selectbox("Model", models)
            instruction = llm.TASKS.get(task) or st.text_input("Instruction")
            if st.button("Run", type="primary", disabled=locked or not instruction):
                st.session_state.pop("answer", None)
                st.session_state["answer"] = st.write_stream(
                    llm.run_task(transcript.text, instruction, model)
                )
            elif "answer" in st.session_state:
                st.write(st.session_state["answer"])
    except llm.OllamaError as error:
        st.error(str(error))

with st.sidebar:
    st.subheader("Saved transcripts")
    entries = history.entries()
    if not entries:
        st.caption("Nothing saved yet.")
    for entry in entries:
        with st.expander(entry.title):
            st.caption(f"{entry.created:%d %b %Y, %H:%M} · {LANGUAGE_NAMES[entry.language]}")
            left, right = st.columns(2)
            if left.button("Open", key=f"open{entry.id}", disabled=page_shows_active):
                recorder.replace(history.load(entry.id))
                st.session_state.pop("answer", None)
                st.rerun()
            if right.button("Delete", key=f"delete{entry.id}"):
                history.delete(entry.id)
                st.rerun()
