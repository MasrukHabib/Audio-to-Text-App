import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode, AudioProcessorBase
import queue
import time

from utils.audio_processing import transcribe_audio_chunk_en, transcribe_audio_chunk_bn
from utils.ollama_integration import process_with_deepseek

st.set_page_config(layout="wide")

st.title("️ Real-Time Audio to Text with Local Models")

st.sidebar.header("Configuration")
language = st.sidebar.selectbox("Select Language", ["English", "Bengali"])
run_llm = st.sidebar.checkbox("Process with Deepseek (Ollama)", value=False)


# A queue to hold the transcribed text
text_queue = queue.Queue()

class AudioProcessor(AudioProcessorBase):
    def __init__(self):
        self.last_transcription_time = time.time()

    def recv(self, frame):
        # Process the audio frame here
        if language == "English":
            text = transcribe_audio_chunk_en(frame.to_ndarray().tobytes())
            if text:
                text_queue.put(text)
        elif language == "Bengali":
            # For Bengali, we might need to accumulate more data
            # This is a simplified example
            text = transcribe_audio_chunk_bn(frame.to_ndarray().tobytes())
            if text:
                text_queue.put(text)

        return frame

webrtc_ctx = webrtc_streamer(
    key="audio-streaming",
    mode=WebRtcMode.SEND_ONLY,
    audio_processor_factory=AudioProcessor,
    media_stream_constraints={"video": False, "audio": True},
)

st.header("Live Transcription")
transcription_placeholder = st.empty()
full_transcription = ""

if webrtc_ctx.state.playing:
    st.info("Recording... Speak into your microphone.")
    while True:
        try:
            text = text_queue.get(timeout=1)
            full_transcription += " " + text
            transcription_placeholder.markdown(full_transcription)
        except queue.Empty:
            pass
else:
    st.info("Click 'Start' to begin transcription.")

if st.button("Process with Deepseek") and full_transcription and run_llm:
    with st.spinner("Deepseek is thinking..."):
        llm_response = process_with_deepseek(full_transcription)
        st.subheader("Deepseek Response:")
        st.write(llm_response)