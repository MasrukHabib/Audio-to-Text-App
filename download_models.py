"""Downloads the speech models. After that, the app works offline.

python download_models.py        both languages
python download_models.py en     only English (or bn: only Bengali)
"""

import argparse
import io
import urllib.request
import zipfile

from speech_to_text.config import VOSK_MODEL, WHISPER_MODEL, WHISPER_REVISION


def download_english() -> None:
    if VOSK_MODEL.is_dir():
        print("English model: ready.")
        return
    print("English model: downloading (40 MB)...", flush=True)
    url = f"https://alphacephei.com/vosk/models/{VOSK_MODEL.name}.zip"
    with urllib.request.urlopen(url, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    archive.extractall(VOSK_MODEL.parent)
    print("English model: ready.")


def download_bengali() -> None:
    from faster_whisper import download_model

    print("Bengali model: downloading if needed (860 MB)...", flush=True)
    download_model(WHISPER_MODEL, revision=WHISPER_REVISION)
    print("Bengali model: ready.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the speech models.")
    parser.add_argument("languages", nargs="*", metavar="en|bn", help="default: both")
    languages = parser.parse_args().languages or ["en", "bn"]
    if unknown := set(languages) - {"en", "bn"}:
        parser.error(f"unknown language: {', '.join(sorted(unknown))}")
    if "en" in languages:
        download_english()
    if "bn" in languages:
        download_bengali()
