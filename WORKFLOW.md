# Project Workflow

The analysis of this project, the plan to improve it, and the progress so far.
Each phase is pushed to `main` when its checks pass.

## Goal

Speak into a microphone and get text back in **English** or **Bengali**, using
speech models that run on your own machine.

## Status

| Phase | Goal | Status |
|---|---|---|
| 0 | Analysis and plan | Done |
| 1 | Make it work | Done |
| 2 | Make it reliable | Done |
| 3 | Add features | Not started |
| 4 | Final check of the whole product | Not started |
| 5 | Website and README | Not started |

## Analysis: what was broken

Line numbers refer to commit `caaaa76`, the version that was analysed.

| # | Problem | Where | Evidence |
|---|---|---|---|
| 1 | `recv_queued` must be `async`. The audio thread crashes after its first batch. | `app.py:29` | Reproduced: `TypeError: a coroutine was expected` |
| 2 | `text_queue` is recreated on every Streamlit rerun, so the UI reads a new, empty queue. | `app.py:20` | Reproduced: later runs see 0 items |
| 3 | Audio is 48 kHz stereo but is treated as mono. English plays at half speed. Bengali is never resampled and plays 6x too slow. | `utils/audio_processing.py:38`, `:76` | Reproduced: a 440 Hz tone came out at 220 Hz and 73 Hz |
| 4 | `full_transcription` resets on every rerun, so text disappears and the Deepseek button never has anything to send. | `app.py:89`, `:121` | From the code |
| 5 | Bengali Whisper gets fragments of about 20 ms, but it needs whole phrases. | `app.py:52` | From the code |
| 6 | Vosk partial results are added as if they were final ("hello hello how hello how are"). | `utils/audio_processing.py:54` | From the code |
| 7 | A fresh install fails: `scipy` is missing, and PyAudio has no Windows wheel for Python 3.14. | `requirements.txt` | Reproduced with a dry-run install |

Smaller problems:

- Both models load at startup, so one missing model stops the whole app.
- The README does not mention downloading the Vosk model.
- All users share one English recognizer and one `temp_audio.wav`, so audio can mix.
- Changing the language while recording has no effect.
- The Ollama call has no timeout and uses a coding model to summarize.
- `pyaudio` and `opencv-python` are never used.
- There are no tests, and debugging relies on `print`.

## Plan

### Phase 1: Make it work

- [x] Make the audio callback `async`; it only queues audio, and a worker thread transcribes.
- [x] Convert audio once, to 16 kHz mono, with `av.AudioResampler`.
- [x] Keep the queue and transcript in `st.session_state`.
- [x] Show partial text live, but save only final text.
- [x] For Bengali, detect pauses and transcribe whole phrases.
- [x] Fix and pin the requirements, target Python 3.12, and write the setup steps.
- [x] Add tests for resampling and for partial/final handling.

### Phase 2: Make it reliable

- [x] Put both engines behind one `Transcriber` interface, in separate modules.
- [x] Load each model only when needed, with one recognizer per session.
- [x] Move model names, paths and the Ollama host into config.
- [x] Add timeouts, logging and clear error messages.
- [x] Add tests for phrase detection and Ollama errors.
- [x] Run lint and tests in GitHub Actions.

### Phase 3: Add features

- [ ] Audio file upload.
- [ ] Export to TXT and SRT with timestamps.
- [ ] Streaming summaries with a choice of model and prompt.
- [ ] Saved transcript history in SQLite.
- [ ] Docker setup.

### Phase 4: Final check

- [ ] Run the full test suite.
- [ ] Run the real app in a browser with real speech, in both languages.
- [ ] Fix whatever that finds.

### Phase 5: Website and README

- [ ] A website where people can try speech-to-text.
- [ ] A README that is easy to follow for someone new.

## Decisions

- **Vosk for English.** It streams, so text appears while you speak.
- **Whisper for Bengali.** It is more accurate on whole phrases, so text appears after each pause.
- **A new Bengali model.** The old `base` model lists a 46% word error rate. Two replacements were
  measured on this project's own pipeline (6 clips from FLEURS, 72 s of speech, CPU only):

  | Model | Word error rate | Speed |
  |---|---|---|
  | `OmiKhan/bangla-asr-whisper-medium-live-ct2` (chosen) | 10.1% | 1.5x real time |
  | `SayedShaun/bengali-whisper-medium-ct2` | 14.7% | 1.0x real time |

  It is already converted for faster-whisper, so PyTorch and BanglaSpeech2Text are no longer needed.
- **The microphone is drawn only on full page runs.** Browser tests showed recordings that ended
  right after START. streamlit-webrtc hangs up if it is not drawn for a few script runs, and
  redrawing it on a timer reloads its frame during the handshake. The transcript therefore
  refreshes alone and that check is off. Result: 18 of 18 starts work, before it was about half.
- **The app only listens on localhost.** Streamlit's default is every network address.
- **Streamlit stays.** FastAPI and a custom frontend only make sense for many simultaneous users.

## How each phase is delivered

1. Build the phase.
2. Run lint and tests locally.
3. Tick the boxes above and update the status table.
4. Commit and push to `main`.
