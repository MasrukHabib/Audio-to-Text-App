"""Downloads the speech models. Run once; after that the app works offline."""

import io
import urllib.request
import zipfile

from speech_to_text.transcribers import VOSK_MODEL, WHISPER_MODEL, WHISPER_REVISION

VOSK_URL = f"https://alphacephei.com/vosk/models/{VOSK_MODEL.name}.zip"


def main() -> None:
    if VOSK_MODEL.is_dir():
        print("English model: already here.")
    else:
        print("English model: downloading (40 MB)...")
        with urllib.request.urlopen(VOSK_URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        archive.extractall(VOSK_MODEL.parent)

    from faster_whisper import download_model

    print("Bengali model: downloading if needed (860 MB)...")
    download_model(WHISPER_MODEL, revision=WHISPER_REVISION)
    print("Done.")


if __name__ == "__main__":
    main()
