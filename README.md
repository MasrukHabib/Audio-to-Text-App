# Audio-to-Text-App

Speak into your microphone and get text in English or Bengali. The speech models
run on your own computer.

## Setup

You need Python 3.12 or 3.13.

```
python -m venv venv
venv\Scripts\activate          (Windows)
source venv/bin/activate       (macOS and Linux)
pip install -r requirements.txt
python download_models.py
streamlit run app.py
```

Then open http://localhost:8501, press START and speak.
