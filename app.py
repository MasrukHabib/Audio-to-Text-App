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
        self.audio_buffer = b""
        self.frame_count = 0
        self.total_bytes_received = 0

    def recv_queued(self, frames):
        # Process accumulated audio frames
        print(f"recv_queued called with {len(frames)} frames")
        
        for frame in frames:
            self.frame_count += 1
            
            # Debug frame properties
            audio_array = frame.to_ndarray()
            print(f"Frame {self.frame_count}: shape={audio_array.shape}, dtype={audio_array.dtype}, sample_rate={frame.sample_rate}")
            
            # Flatten 2D array to 1D if needed (WebRTC gives us (1, 1920) shape)
            if audio_array.ndim > 1:
                audio_array = audio_array.flatten()
            
            # Convert frame to bytes and add to buffer
            audio_data = audio_array.tobytes()
            self.audio_buffer += audio_data
            self.total_bytes_received += len(audio_data)
            
            print(f"Frame {self.frame_count}, Added {len(audio_data)} bytes, Total buffer: {len(self.audio_buffer)} bytes")
            
        # Process when we have enough data (reduced threshold)
        if len(self.audio_buffer) >= 3840:  # Process each frame
            try:
                print(f"Processing audio buffer of {len(self.audio_buffer)} bytes for language: {language}")
                
                if language == "English":
                    text = transcribe_audio_chunk_en(self.audio_buffer)
                    print(f"English transcription result: '{text}'")
                    if text and text.strip():
                        text_queue.put(f"[EN] {text.strip()}")
                elif language == "Bengali":
                    text = transcribe_audio_chunk_bn(self.audio_buffer)
                    print(f"Bengali transcription result: '{text}'")
                    if text and text.strip():
                        text_queue.put(f"[BN] {text.strip()}")
                        
            except Exception as e:
                print(f"Transcription error: {e}")
                text_queue.put(f"ERROR: {str(e)}")
            
            # Clear buffer after processing
            self.audio_buffer = b""

        return frames

webrtc_ctx = webrtc_streamer(
    key="audio-streaming",
    mode=WebRtcMode.SENDONLY,
    audio_processor_factory=AudioProcessor,
    media_stream_constraints={"video": False, "audio": True},
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    }
)

st.header("Live Transcription")
transcription_placeholder = st.empty()
debug_placeholder = st.empty()
full_transcription = ""

if webrtc_ctx.state.playing:
    st.info("🎤 Recording... Speak into your microphone.")
    st.success(f"WebRTC State: {webrtc_ctx.state}")
    
    # Check for new transcriptions without blocking
    try:
        queue_size = text_queue.qsize()
        debug_placeholder.text(f"Queue size: {queue_size} | WebRTC Playing: {webrtc_ctx.state.playing}")
        
        while not text_queue.empty():
            text = text_queue.get_nowait()
            full_transcription += " " + text
        
        if full_transcription:
            transcription_placeholder.markdown(f"**Transcription:** {full_transcription}")
        else:
            transcription_placeholder.markdown("*Listening for speech...*")
            
    except queue.Empty:
        pass
        
    # Auto-refresh every 0.1 seconds
    time.sleep(0.1)
    st.rerun()
else:
    st.info("Click 'Start' to begin transcription.")
    debug_placeholder.text(f"Not recording | WebRTC State: {webrtc_ctx.state}")
    if full_transcription:
        transcription_placeholder.markdown(f"**Final Transcription:** {full_transcription}")

if st.button("Process with Deepseek") and full_transcription and run_llm:
    with st.spinner("Deepseek is thinking..."):
        llm_response = process_with_deepseek(full_transcription)
        st.subheader("Deepseek Response:")
        st.write(llm_response)