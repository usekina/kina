import pytest

import conversation_assistant as assistant


class LocalModel:
    def __init__(self):
        self.resets = 0
        self.request = None
    def tokenize(self, text):
        return list(text)
    def reset(self):
        self.resets += 1
    def create_chat_completion(self, **kwargs):
        self.request = kwargs
        return {"choices": [{"message": {"content": "You mentioned a walk. What did you notice?"}}]}


def test_local_reply_is_opt_in_and_receives_no_scores_or_identity():
    model = LocalModel()
    with pytest.raises(PermissionError):
        assistant.reply_to_reflection("Synthetic passage", "中文", consent=False, model=model)
    assert model.request is None
    answer = assistant.reply_to_reflection("A walk in the park.", "中文", consent=True, model=model)
    assert answer
    assert "Chinese" in model.request["messages"][0]["content"]
    assert model.request["messages"][1]["content"] == "Recording passage:\nA walk in the park."
    assert model.resets == 2
    assert model.request["max_tokens"] == 220


def test_context_is_reset_after_failure():
    model = LocalModel()
    def fail(**kwargs):
        raise RuntimeError("Synthetic failure")
    model.create_chat_completion = fail
    with pytest.raises(RuntimeError):
        assistant.reply_to_reflection("A walk.", "English", consent=True, model=model)
    assert model.resets == 2


def test_missing_local_model_is_explicit_and_has_no_download_fallback(monkeypatch):
    monkeypatch.delenv("KINABOT_ASSISTANT_MODEL_PATH", raising=False)
    assert not assistant.assistant_configured()
    assistant._local_assistant.cache_clear()
    with pytest.raises(assistant.AssistantUnavailable):
        assistant.reply_to_reflection("", "English", consent=True)
