import pytest
import streamlit_webrtc
from streamlit.testing.v1 import AppTest

from speech_to_text import config, engines, llm
from speech_to_text.engines import Segment


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "HISTORY_DB", tmp_path / "history.db")
    monkeypatch.setattr(engines, "preload", lambda language: None)
    # It needs a real browser. Everything around it is tested here.
    monkeypatch.setattr(streamlit_webrtc, "webrtc_streamer", lambda **options: None)
    return AppTest.from_file("../app.py", default_timeout=20).run()


def button(app, label):
    return next(button for button in app.button if button.label == label)


def test_page_opens_with_nothing_to_save(app):
    assert not app.exception
    assert button(app, "Save").disabled
    assert button(app, "Clear").disabled


def test_save_clear_open_and_delete(app):
    app.session_state["recorder"].replace([Segment(0, 1, "good morning everyone")])
    app.run()
    button(app, "Save").click().run()
    button(app, "Clear").click().run()
    assert not any(text.value for text in app.text)
    button(app, "Open").click().run()
    assert app.text[0].value == "good morning everyone"
    button(app, "Delete").click().run()
    assert not any(button.label == "Open" for button in app.button)
    assert not app.exception


def test_page_survives_ollama_not_running(app, monkeypatch):
    monkeypatch.setattr(llm, "OLLAMA_HOST", "http://127.0.0.1:9")
    app.toggle[0].set_value(True).run()
    assert not app.exception
    assert "Ollama" in app.error[0].value
