# Audio to Text

Speak into your microphone and read it as text, in **English** or **Bengali**.
The speech models run on your own computer, so your voice never leaves it.

![The app with a Bengali transcript](website/screenshot.png)

## What it can do

- Show text live while you speak
- Turn audio and video files into text
- Save transcripts, and export them as text or subtitles (SRT)
- Summarize, list action items or fix punctuation with a local AI model (optional)
- Work without internet, once it is set up

## Start the app

You need [Python 3.12 or 3.13](https://www.python.org/downloads/) and
[Git](https://git-scm.com/downloads). Open a terminal and run:

**Windows**

```
git clone https://github.com/MasrukHabib/Audio-to-Text-App.git
cd Audio-to-Text-App
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python download_models.py
streamlit run app.py
```

**macOS and Linux**

```
git clone https://github.com/MasrukHabib/Audio-to-Text-App.git
cd Audio-to-Text-App
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python download_models.py
streamlit run app.py
```

**Docker**

```
git clone https://github.com/MasrukHabib/Audio-to-Text-App.git
cd Audio-to-Text-App
docker compose up
```

Then open <http://localhost:8501>. The models are about 120 MB and are downloaded once.

Next time, only activate the environment and run `streamlit run app.py`.

## Use it

1. Choose the language at the left.
2. Press **START** and allow the microphone.
3. Speak. Pale text can still change. It becomes final when you pause.
4. Press **STOP**. Now you can save, export or clear the text.

To transcribe a recording, open the **Audio file** tab.

### Summaries (optional)

Install [Ollama](https://ollama.com), then get a model:

```
ollama pull gemma3
```

In the app, turn on **Work on the text with a local AI model**.

## Try it without installing

The [`website`](website) folder has a page where people can try speech to text in their
browser. To open it on your computer:

```
python -m http.server 8000 --directory website
```

Then go to <http://localhost:8000>. To put it online, upload the folder to any web host that
uses `https://`. For GitHub Pages, choose **Settings → Pages → Source: GitHub Actions**, then run
the **Publish website** workflow in the **Actions** tab.

## If something goes wrong

| Problem | What to do |
|---|---|
| "The model is missing" | Run `python download_models.py` |
| `pip install` finds no matching version | Check `python --version`. It must be 3.12 or 3.13 |
| No text appears | Press **SELECT DEVICE** and choose the right microphone |
| The microphone is blocked | Allow it in the address bar of the browser |
| "Ollama is not running" | Start Ollama |
| Many wrong words | Speak clearly, close to the microphone, in a quiet room |

## Settings

Set these as environment variables before you start the app. All are optional.

| Name | Default | Meaning |
|---|---|---|
| `VOSK_MODEL` | `models/vosk-model-small-en-us-0.15` | Folder of the English model. [Larger models](https://alphacephei.com/vosk/models) make fewer mistakes |
| `BENGALI_MODEL` | `models/bangla-zipformer` | Folder of the Bengali model |
| `VAD_MODEL` | `models/silero_vad.onnx` | Model that finds the pauses |
| `OLLAMA_HOST_URL` | `http://localhost:11434` | Address of Ollama |
| `HISTORY_DB` | `data/history.db` | Where transcripts are saved |
| `ICE_SERVERS` | none | STUN servers, needed when the browser is on another computer |
| `LOG_LEVEL` | `INFO` | `DEBUG` shows more |

The app only accepts connections from your own computer. It has no login, so do not open it to a
network you do not trust.

## For developers

```
pip install -r requirements-dev.txt
python -m pytest
ruff check .
```

| Path | What it does |
|---|---|
| `app.py` | The page |
| `speech_to_text/audio.py` | Converts any audio to 16 kHz mono |
| `speech_to_text/phrases.py` | Finds the pauses |
| `speech_to_text/engines/` | The English and Bengali models |
| `speech_to_text/session.py` | Transcribes in the background |
| `speech_to_text/llm.py` | Talks to Ollama |
| `website/` | The page that runs in the browser |

[WORKFLOW.md](WORKFLOW.md) explains what was improved, why, and what the known limits are.

## Credits

| What | Made by | License |
|---|---|---|
| [Bangla Zipformer](https://huggingface.co/SayedShaun/bangla-zipformer-onnx) | Sayed Shaun | CC BY-SA 4.0 |
| [Vosk](https://alphacephei.com/vosk/) and its English model | Alpha Cephei | Apache 2.0 |
| [Whisper tiny](https://huggingface.co/onnx-community/whisper-tiny.en) (website) | OpenAI | Apache 2.0 |
| [Silero VAD](https://huggingface.co/onnx-community/silero-vad) | Silero Team | MIT |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) (speech samples) | Google | CC BY 4.0 |
| Hind Siliguri (website font) | Indian Type Foundry | OFL |
