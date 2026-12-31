import logging
from functools import partial

import streamlit as st
from streamlit_webrtc import AudioProcessorBase, WebRtcMode, webrtc_streamer

from speech_to_text import config, llm
from speech_to_text.engines import LANGUAGES, load_transcriber, preload
from speech_to_text.session import Recorder

logging.basicConfig(
    level=config.LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

# These log every network address and audio frame.
for noisy in ("streamlit_webrtc", "aioice", "faster_whisper"):
    logging.getLogger(noisy).setLevel(logging.ERROR)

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


st.set_page_config(page_title="Audio to Text", page_icon="🎙️", layout="wide")
st.title("🎙️ Real-Time Audio to Text")

# The recorder lives in the session, as the rest of this script runs again on every click.
recorder: Recorder = st.session_state.setdefault("recorder", Recorder())

language = st.sidebar.selectbox(
    "Language", list(LANGUAGES), disabled=recorder.active, help="Stop recording to change this."
)

preload(LANGUAGES[language])  # In the background, so the first words come sooner.

# streamlit-webrtc hangs up when it was not drawn for a few script runs, as it takes that
# for a visit to another page. The transcript below refreshes without drawing it, and this
# app has only one page, so switch that check off. It has no public setting (0.79.1).
if "microphone" in st.session_state:
    st.session_state["microphone"]._last_rendered_run_count = None

# Keep this out of any fragment: redrawing it on a timer can reload its frame in the
# browser while the connection is being made, which ends the recording.
webrtc_streamer(
    key="microphone",
    mode=WebRtcMode.SENDONLY,
    audio_processor_factory=partial(MicrophoneProcessor, recorder, LANGUAGES[language]),
    media_stream_constraints={"video": False, "audio": True},
    rtc_configuration={"iceServers": [{"urls": url} for url in config.ICE_SERVERS]},
)

page_shows_active = recorder.active


@st.fragment(run_every=0.3 if page_shows_active else None)
def show_transcript() -> None:
    now = recorder.snapshot()
    if now.error:
        st.error(now.error)
    elif now.status in STATUS:
        st.info(STATUS[now.status])
    with st.container(border=True, height=300):
        if now.text or now.partial:
            st.text(now.text)
            st.caption(now.partial)
        else:
            st.caption("Press START and speak. Your text appears here.")
    if page_shows_active and now.status == "idle":
        st.rerun()  # The recording is over: turn the rest of the page back on.


show_transcript()

text = recorder.snapshot().text
left, right = st.columns(2)
if left.button("Clear", disabled=page_shows_active or not text):
    recorder.clear()
    st.rerun()
if right.button("Summarize with Ollama", disabled=page_shows_active or not text):
    try:
        models = llm.list_models()
        if models:
            st.write_stream(llm.run_task(text, llm.TASKS["Summary"], models[0]))
        else:
            st.warning("Ollama has no models yet. Run: ollama pull gemma3")
    except llm.OllamaError as error:
        st.error(str(error))
