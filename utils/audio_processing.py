import pyaudio
from vosk import Model, KaldiRecognizer
from banglaspeech2text import Speech2Text
import json

# --- English Transcription ---
VOSK_MODEL_PATH_EN = "models/vosk-model-small-en-us-0.15" # Path to your Vosk English model
vosk_model_en = Model(VOSK_MODEL_PATH_EN)
recognizer_en = KaldiRecognizer(vosk_model_en, 16000)

# --- Bengali Transcription ---
stt_bn = Speech2Text("base") # Or choose another model size like 'small' or 'large'

def transcribe_audio_chunk_en(chunk):
    """
    Transcribes a chunk of English audio data.
    """
    if recognizer_en.AcceptWaveform(chunk):
        result = json.loads(recognizer_en.Result())
        return result.get("text", "")
    else:
        partial_result = json.loads(recognizer_en.PartialResult())
        return partial_result.get("partial", "")

def transcribe_audio_chunk_bn(chunk):
    """
    Transcribes a chunk of Bengali audio data.
    This is a simplified example; real-time streaming with BanglaSpeech2Text
    might require more complex handling of audio segments.
    """
    try:
        # For simplicity, we'll write the chunk to a temporary wav file.
        # A more advanced implementation would handle the byte stream directly.
        with open("temp_audio.wav", "wb") as f:
            f.write(chunk)
        
        transcription = stt_bn.recognize("temp_audio.wav")
        return transcription
    except Exception as e:
        return f"Error in Bengali transcription: {e}"