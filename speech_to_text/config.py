"""Settings. Each can be changed with the environment variable named in its line."""

import os
from pathlib import Path

# English speech model: the folder of an unpacked model from alphacephei.com/vosk/models
VOSK_MODEL = Path(os.getenv("VOSK_MODEL", "models/vosk-model-small-en-us-0.15"))

# Bengali speech model: a faster-whisper model on Hugging Face, or a local folder.
_DEFAULT_WHISPER = "OmiKhan/bangla-asr-whisper-medium-live-ct2"
WHISPER_MODEL = os.getenv("WHISPER_MODEL", _DEFAULT_WHISPER)
# A fixed revision: the model cannot change under us, and no network is needed to load it.
WHISPER_REVISION = os.getenv("WHISPER_REVISION") or (
    "e76c655241603586cc83e12b7a61daaf765e85b5" if WHISPER_MODEL == _DEFAULT_WHISPER else None
)
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")  # "cuda" needs the NVIDIA libraries.

OLLAMA_HOST = os.getenv("OLLAMA_HOST_URL", "http://localhost:11434").rstrip("/")

# Only needed when the browser is on another machine, for example
# "stun:stun.l.google.com:19302". Several addresses are separated by commas.
ICE_SERVERS = [url.strip() for url in os.getenv("ICE_SERVERS", "").split(",") if url.strip()]

HISTORY_DB = Path(os.getenv("HISTORY_DB", "data/history.db"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
