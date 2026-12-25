from streamlit.testing.v1 import AppTest
from reflection_topics import TOPICS, next_topic, topic_text


def test_thirty_unique_topics_in_all_supported_languages():
    assert len(TOPICS) == 30
    for language in ("English", "日本語", "中文"):
        texts = [topic_text(i, language) for i in range(30)]
        assert len(set(texts)) == 30 and all(texts)
    for previous in range(30):
        choices = []
        next_topic(previous, chooser=lambda xs: choices.extend(xs) or xs[0])
        assert len(choices) == 29 and previous not in choices


def test_topic_button_shuffle_language_and_clear_without_ai():
    app = AppTest.from_string('''
import streamlit as st
from reflection_ui import render_recording_assistant
st.session_state.ui_language = "中文"
language = st.selectbox("Speaking language", ["中文", "日本語", "English"])
active, prompt = render_recording_assistant(language, 0)
st.text(str(active))
st.text(prompt)
''', default_timeout=15).run()
    assert app.text[0].value == "False"
    next(b for b in app.button if b.label == "给我一个话题").click().run()
    assert not app.exception and not app.error
    first = app.session_state["topic_index"]
    assert app.text[1].value == topic_text(first, "中文")
    next(b for b in app.button if b.label == "换一个").click().run()
    second = app.session_state["topic_index"]
    assert second != first
    app.selectbox[0].set_value("日本語").run()
    assert app.text[1].value == topic_text(second, "日本語")
    next(b for b in app.button if b.label == "不选话题，自由说").click().run()
    assert not app.exception
    assert app.text[0].value == "False" and app.text[1].value == ""
