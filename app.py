from functools import partial

import streamlit as st
from streamlit_webrtc import AudioProcessorBase, WebRtcMode, webrtc_streamer

from speech_to_text.session import Recorder
from speech_to_text.transcribers import LANGUAGES, load_transcriber
from utils.ollama_integration import process_with_deepseek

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
        return frames

    def on_ended(self) -> None:
        self._recorder.stop()


st.set_page_config(page_title="Audio to Text", page_icon="🎙️", layout="wide")
st.title("🎙️ Real-Time Audio to Text")

# The recorder lives in the session, as the rest of this script runs again on every click.
recorder: Recorder = st.session_state.setdefault("recorder", Recorder())

language = st.sidebar.selectbox(
    "Language", list(LANGUAGES), disabled=recorder.active, help="Stop recording to change this."
)

webrtc_streamer(
    key="microphone",
    mode=WebRtcMode.SENDONLY,
    audio_processor_factory=partial(MicrophoneProcessor, recorder, LANGUAGES[language]),
    media_stream_constraints={"video": False, "audio": True},
    rtc_configuration={"iceServers": []},
)

was_active = recorder.active


@st.fragment(run_every=0.3 if was_active else None)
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
    if was_active and now.status == "idle":
        st.rerun()  # The recording is over, so turn the buttons below back on.


st.header("Transcript")
show_transcript()

text = recorder.snapshot().text
left, right = st.columns(2)
if left.button("Clear", disabled=was_active or not text):
    recorder.clear()
    st.rerun()
if right.button("Summarize with Ollama", disabled=was_active or not text):
    with st.spinner("Summarizing…"):
        st.write(process_with_deepseek(text))
