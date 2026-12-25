"""Synthetic UI acceptance: real storage and widgets, no accounts/network/model."""
import io
import wave

import pytest
from streamlit.testing.v1 import AppTest

import database
from reflection_store import get_reflection, get_transcript_revisions
from test_private_reflections import complete, sample


@pytest.fixture
def review(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "ui.sqlite3")
    database.init_db()
    owner = database.upsert_user("synthetic-ui-owner")
    audio = io.BytesIO()
    with wave.open(audio, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"\0\0" * 48000)
    record = sample()
    record["audio"] = audio.getvalue()
    sid, _, _ = complete(owner, reflection=record)
    app = AppTest.from_string(f'''
from reflection_ui import render_private_record
render_private_record({owner}, {sid}, "English")
''', default_timeout=15).run()
    return app, owner, sid


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_review_correct_and_replay_without_overwriting(review):
    app, owner, sid = review
    assert not app.exception
    original = get_reflection(owner, sid)["transcript"]
    assert next(t for t in app.text_area if t.label == "Recognized transcript · original").value == original
    next(t for t in app.text_area if t.label == "Corrected text").set_value("A happy walk.")
    button(app, "Save correction").click().run()
    assert not app.exception
    assert get_transcript_revisions(owner, sid)[0]["transcript"] == "A happy walk."
    assert get_reflection(owner, sid)["transcript"] == original
    button(app, "Play from here").click().run()
    assert not app.exception
    assert app.session_state[f"playback_start_{sid}"] == 0.0


def test_delete_confirmed_record_and_rerender(review):
    app, owner, sid = review
    app.session_state[f"assistant_reply_{sid}1"] = "Another record's reply"
    assert button(app, "Delete recording and result").disabled
    next(c for c in app.checkbox if c.label == "Confirm deletion").check().run()
    button(app, "Delete recording and result").click().run()
    assert not app.exception
    assert get_reflection(owner, sid) is None
    assert app.session_state[f"assistant_reply_{sid}1"] == "Another record's reply"
    assert database.count_tests_today(owner, "2026-12-25") == 1


@pytest.mark.parametrize("segments", [None, [{}], [{"start": -1, "end": 2, "text": "x"}],
                                    [{"start": 2, "end": 1, "text": "x"}]])
def test_invalid_timing_cannot_enter_saved_record(review, segments):
    _, owner, _ = review
    record = sample()
    record["segments"] = segments
    with pytest.raises(ValueError):
        complete(owner, key="bad-timing", reflection=record)
    assert database.count_tests_today(owner, "2026-12-25") == 1
