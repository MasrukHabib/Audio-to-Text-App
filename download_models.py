"""Downloads the speech models. After that, the app works offline.

python download_models.py        both languages
python download_models.py en     only English (or bn: only Bengali)
"""

import argparse
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

from speech_to_text.config import BENGALI_MODEL, VAD_MODEL, VOSK_MODEL

VOSK_URL = f"https://alphacephei.com/vosk/models/{VOSK_MODEL.name}.zip"

# Fixed versions with checksums: a changed or broken download is never used.
_BENGALI = (
    "https://huggingface.co/SayedShaun/bangla-zipformer-onnx/resolve/"
    "0cb53514d7f1e378457802f10ea805e80a75bfec"
)
_SILERO = (
    "https://huggingface.co/onnx-community/silero-vad/resolve/"
    "e71cae966052b992a7eca6b17738916ce0eca4ec"
)
BENGALI_FILES = [
    (
        f"{_BENGALI}/int8/encoder.onnx",
        BENGALI_MODEL / "encoder.onnx",
        "43d5bdfc8e956c8137b8652fca347a4deb8ae6742cc0a2840db47c02a5c4cd4a",
    ),
    (
        f"{_BENGALI}/int8/decoder.onnx",
        BENGALI_MODEL / "decoder.onnx",
        "a183a765346a050c8577dc947cb96e69beecb8a83a73ebef48ad0cdd387e18df",
    ),
    (
        f"{_BENGALI}/int8/joiner.onnx",
        BENGALI_MODEL / "joiner.onnx",
        "bd9d5b3a02b0550fc09e55f222dce6ac72d38396b5c5087c462d67d0cb840fb4",
    ),
    (
        f"{_BENGALI}/tokens.txt",
        BENGALI_MODEL / "tokens.txt",
        "8edb5b3ef2587207c86cc3966f3f729ec3845250d3b040e5ba916ce935fcae2b",
    ),
    (
        f"{_SILERO}/onnx/model.onnx",
        VAD_MODEL,
        "a4a068cd6cf1ea8355b84327595838ca748ec29a25bc91fc82e6c299ccdc5808",
    ),
]


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def download_english() -> None:
    if not VOSK_MODEL.is_dir():
        print("English model: downloading (40 MB)...", flush=True)
        zipfile.ZipFile(io.BytesIO(fetch(VOSK_URL))).extractall(VOSK_MODEL.parent)
    print("English model: ready.")


def download_bengali() -> None:
    missing = [entry for entry in BENGALI_FILES if not entry[1].is_file()]
    if missing:
        print("Bengali model: downloading (76 MB)...", flush=True)
    for url, path, checksum in missing:
        save_checked(fetch(url), path, checksum)
    print("Bengali model: ready.")


def save_checked(data: bytes, path: Path, checksum: str) -> None:
    if hashlib.sha256(data).hexdigest() != checksum:
        raise SystemExit(f"The download of {path.name} is damaged. Please try again.")
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".part")
    unfinished.write_bytes(data)
    unfinished.replace(path)  # So that a file with the final name is always complete.


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the speech models.")
    parser.add_argument("languages", nargs="*", metavar="en|bn", help="default: both")
    languages = parser.parse_args().languages or ["en", "bn"]
    if unknown := set(languages) - {"en", "bn"}:
        parser.error(f"unknown language: {', '.join(sorted(unknown))}")
    if "en" in languages:
        download_english()
    if "bn" in languages:
        download_bengali()


if __name__ == "__main__":
    main()
