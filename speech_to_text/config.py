"""Settings. Each can be changed with the environment variable named in its line."""

import os
from pathlib import Path

# English speech model: the folder of an unpacked model from alphacephei.com/vosk/models
VOSK_MODEL = Path(os.getenv("VOSK_MODEL", "models/vosk-model-small-en-us-0.15"))

# Bengali speech model: a folder with a transducer model for sherpa-onnx.
BENGALI_MODEL = Path(os.getenv("BENGALI_MODEL", "models/bangla-zipformer"))
VAD_MODEL = Path(os.getenv("VAD_MODEL", "models/silero_vad.onnx"))  # Finds the pauses.

OLLAMA_HOST = os.getenv("OLLAMA_HOST_URL", "http://localhost:11434").rstrip("/")

# Only needed when the browser is on another machine, for example
# "stun:stun.l.google.com:19302". Several addresses are separated by commas.
ICE_SERVERS = [url.strip() for url in os.getenv("ICE_SERVERS", "").split(",") if url.strip()]

HISTORY_DB = Path(os.getenv("HISTORY_DB", "data/history.db"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
