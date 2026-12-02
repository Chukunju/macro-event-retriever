from types import SimpleNamespace

import pytest

from src import config
from src.generation import llm


class FakeClient:
    behaviour = {}
    calls = []
    budgets = []

    def __init__(self, api_key=None, http_options=None):
        self.models = self

    def generate_content(self, model, contents, config):
        FakeClient.calls.append(model)
        FakeClient.budgets.append(config.max_output_tokens)
        outcome = FakeClient.behaviour[model]
        if isinstance(outcome, list):
            outcome = outcome.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, SimpleNamespace):
            return outcome
        return SimpleNamespace(text=outcome)


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    FakeClient.calls = []
    FakeClient.budgets = []
    monkeypatch.setattr("google.genai.Client", FakeClient)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "abc123")
    monkeypatch.setattr(config, "LLM_MODEL", "model-a")
    monkeypatch.setattr(llm, "FALLBACK_MODELS", ["model-b", "model-c"])


def test_falls_back_when_primary_is_overloaded():
    FakeClient.behaviour = {"model-a": Exception("503 UNAVAILABLE high demand"), "model-b": '{"ok": 1}'}
    assert llm.gemini_llm("s", "u") == '{"ok": 1}'
    assert FakeClient.calls == ["model-a"] * 3 + ["model-b"]


def test_unavailable_model_is_skipped_without_retrying():
    FakeClient.behaviour = {"model-a": Exception("404 NOT_FOUND no longer available"), "model-b": '{"ok": 2}'}
    assert llm.gemini_llm("s", "u") == '{"ok": 2}'
    assert FakeClient.calls == ["model-a", "model-b"]


def test_non_transient_errors_are_raised_immediately():
    FakeClient.behaviour = {"model-a": Exception("400 INVALID_ARGUMENT API key not valid")}
    with pytest.raises(Exception, match="400"):
        llm.gemini_llm("s", "u")
    assert FakeClient.calls == ["model-a"]


def test_gives_up_after_every_model_fails():
    boom = Exception("429 RESOURCE_EXHAUSTED")
    FakeClient.behaviour = {"model-a": boom, "model-b": boom, "model-c": boom}
    with pytest.raises(Exception, match="429"):
        llm.gemini_llm("s", "u")
    assert len(FakeClient.calls) == 9


class ReadTimeout(Exception):
    pass


def test_slow_model_is_skipped_without_retrying():
    FakeClient.behaviour = {"model-a": ReadTimeout(), "model-b": '{"ok": 3}'}
    assert llm.gemini_llm("s", "u") == '{"ok": 3}'
    assert FakeClient.calls == ["model-a", "model-b"]


def test_truncated_output_is_retried_with_a_bigger_budget():
    cut = SimpleNamespace(text='{"summary": "cut', candidates=[SimpleNamespace(finish_reason="FinishReason.MAX_TOKENS")])
    full = SimpleNamespace(text='{"summary": "ok"}', candidates=[SimpleNamespace(finish_reason="FinishReason.STOP")])
    FakeClient.behaviour = {"model-a": [cut, full]}
    assert llm.gemini_llm("s", "u") == '{"summary": "ok"}'
    assert FakeClient.calls == ["model-a", "model-a"]
    assert FakeClient.budgets == [8192, 16384]


class ReadError(Exception):
    pass


def test_dropped_connection_is_retried_then_falls_back():
    FakeClient.behaviour = {"model-a": ReadError("[WinError 10054] connection closed"), "model-b": '{"ok": 4}'}
    assert llm.gemini_llm("s", "u") == '{"ok": 4}'
    assert FakeClient.calls == ["model-a"] * 3 + ["model-b"]
