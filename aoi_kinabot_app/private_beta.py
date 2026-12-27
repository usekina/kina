"""Optional private launch gate; no credentials are stored in source or URLs."""
import hashlib
import hmac
import time

import streamlit as st


def matches_key(candidate: str, configured: str) -> bool:
    return bool(configured) and hmac.compare_digest(
        candidate.encode("utf-8"), configured.encode("utf-8")
    )


def require_private_access(configured: str):
    fingerprint = hashlib.sha256(configured.encode("utf-8")).hexdigest()
    if configured and st.session_state.get("private_beta_access") == fingerprint:
        return
    st.title("KinaBot · Private preview")
    st.caption("私人测试版 · プライベートプレビュー")
    if not configured:
        st.error("Private preview is unavailable. Ask the operator to configure access.")
        st.stop()
    with st.form("private_beta_login", clear_on_submit=True):
        key = st.text_input("Preview access key / 访问口令", type="password")
        submitted = st.form_submit_button("Enter preview / 进入测试")
    if submitted:
        if time.monotonic() < st.session_state.get("private_beta_retry_after", 0):
            st.error("Please wait before trying again.")
        elif matches_key(key, configured):
            st.session_state.private_beta_access = fingerprint
            st.session_state.private_beta_attempts = 0
            st.rerun()
        else:
            attempts = st.session_state.get("private_beta_attempts", 0) + 1
            st.session_state.private_beta_attempts = attempts
            if attempts >= 5:
                st.session_state.private_beta_retry_after = time.monotonic() + 60
            st.error("Access key not accepted.")
    st.stop()
