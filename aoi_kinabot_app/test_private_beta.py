from streamlit.testing.v1 import AppTest
from private_beta import matches_key


def test_key_validation_fails_closed():
    assert not matches_key("", "")
    assert not matches_key("wrong", "synthetic-key")
    assert matches_key("synthetic-key", "synthetic-key")


def test_private_gate_blocks_then_unlocks_and_rotation_relocks():
    app = AppTest.from_string('''
import streamlit as st
from private_beta import require_private_access
require_private_access(st.session_state.get("configured", "synthetic-key"))
st.text("Private content")
''', default_timeout=15).run()
    assert not app.text
    app.text_input[0].set_value("wrong")
    app.button[0].click().run()
    assert app.error and not app.text
    app.text_input[0].set_value("synthetic-key")
    app.button[0].click().run()
    assert not app.exception
    assert app.text[0].value == "Private content"
    rotated = AppTest.from_string('''
import hashlib
import streamlit as st
from private_beta import require_private_access
st.session_state.private_beta_access = hashlib.sha256(b"synthetic-key").hexdigest()
require_private_access("rotated-synthetic-key")
st.text("Private content")
''', default_timeout=15).run()
    assert not rotated.exception and not rotated.text
