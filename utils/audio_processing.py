import pyaudio
from vosk import Model, KaldiRecognizer
from banglaspeech2text import Speech2Text
import json

# --- English Transcription ---
VOSK_MODEL_PATH_EN = "models/vosk-model-small-en-us-0.15" 
vosk_model_en = Model(VOSK_MODEL_PATH_EN)
recognizer_en = KaldiRecognizer(vosk_model_en, 16000)

# --- Bengali Transcription ---
stt_bn = Speech2Text("base") 

def transcribe_audio_chunk_en(chunk):
    """
    Transcribes a chunk of English audio data.
    VOSK expects 16kHz, 16-bit, mono PCM audio data.
    """
    try:
        import numpy as np
        from scipy import signal
        
        # Convert bytes to numpy array of int16
        audio_data = np.frombuffer(chunk, dtype=np.int16)
        
        # If it's 2D (channels, samples), flatten to 1D
        if audio_data.ndim > 1:
            audio_data = audio_data.flatten()
        
        # Reshape if needed - WebRTC gives us (1, 1920) shape
        if len(audio_data) == 3840:  # 1920 samples * 2 bytes per sample
            audio_data = audio_data.reshape(-1)  # Flatten to 1D
        
        print(f"Audio data shape after processing: {audio_data.shape}")
        
        # Resample from 48kHz to 16kHz (downsample by factor of 3)
        # 1920 samples at 48kHz = 1920/3 = 640 samples at 16kHz
        downsampled = signal.decimate(audio_data, 3)  # Downsample by factor of 3
        
        # Convert back to bytes for VOSK
        audio_bytes = downsampled.astype(np.int16).tobytes()
        
        print(f"Original: {len(audio_data)} samples, Downsampled: {len(downsampled)} samples, Bytes: {len(audio_bytes)}")
        
        if recognizer_en.AcceptWaveform(audio_bytes):
            result = json.loads(recognizer_en.Result())
            text = result.get("text", "")
            print(f"Final result: '{text}'")
            return text
        else:
            partial_result = json.loads(recognizer_en.PartialResult())
            text = partial_result.get("partial", "")
            print(f"Partial result: '{text}'")
            return text
            
    except Exception as e:
        print(f"Error in English transcription: {e}")
        import traceback
        traceback.print_exc()
        return ""

def transcribe_audio_chunk_bn(chunk):
    """
    Transcribes a chunk of Bengali audio data.
    Creates a proper WAV file from raw audio data for BanglaSpeech2Text.
    """
    try:
        import wave
        import io
        
        # Create a WAV file in memory
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, 'wb') as wav_file:
            wav_file.setnchannels(1)  # Mono
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(16000)  # 16kHz
            wav_file.writeframes(chunk)
        
        # Save to temporary file (required by BanglaSpeech2Text)
        wav_buffer.seek(0)
        with open("temp_audio.wav", "wb") as f:
            f.write(wav_buffer.getvalue())
        
        transcription = stt_bn.recognize("temp_audio.wav")
        
        # Clean up temp file
        import os
        if os.path.exists("temp_audio.wav"):
            os.remove("temp_audio.wav")
            
        return transcription if transcription else ""
        
    except Exception as e:
        print(f"Bengali transcription error: {e}")
        return ""