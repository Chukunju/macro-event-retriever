from pathlib import Path

from streamlit.testing.v1 import AppTest

import src.api.service as service_mod
import src.generation.validated as validated
import src.retrieval.embedder as embedder_mod
import src.retrieval.index as index_mod
from src.retrieval.embedder import HashEmbedder
from tests.test_api import broken_llm, col, good_llm  # noqa: F401  (col is a pytest fixture)
from tests.test_paths import toy_prices

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _app(monkeypatch, col, llm):
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setattr(embedder_mod, "SentenceEmbedder", HashEmbedder)
    monkeypatch.setattr(index_mod, "get_collection", lambda path: col)
    monkeypatch.setattr(validated, "gemini_llm", llm)
    monkeypatch.setattr(service_mod, "load_prices", lambda path=None: toy_prices())
    return AppTest.from_file(str(APP), default_timeout=60).run()


def test_guided_question_with_ai_summary(monkeypatch, col):
    at = _app(monkeypatch, col, good_llm)
    assert not at.exception
    at.button(key="ask_ai").click().run()
    assert not at.exception
    assert any("Validated" in s.value for s in at.success)
    assert any("kpi-v" in m.value for m in at.markdown)
    assert len(at.dataframe) == 1


def test_instant_mode_skips_the_language_model(monkeypatch, col):
    at = _app(monkeypatch, col, broken_llm)
    at.button(key="ask_fast").click().run()
    assert not at.exception and not at.error and not at.success
    assert len(at.dataframe) == 1


def test_language_model_outage_keeps_the_events(monkeypatch, col):
    at = _app(monkeypatch, col, broken_llm)
    at.button(key="ask_ai").click().run()
    assert not at.exception
    assert any("unavailable" in e.value for e in at.error)
    assert len(at.dataframe) == 1


def test_colour_blind_palette_and_filters_do_not_break_the_page(monkeypatch, col):
    at = _app(monkeypatch, col, good_llm)
    at.button(key="ask_ai").click().run()
    at.sidebar.selectbox[0].select("Blue / orange (colour-blind friendly)").run()
    at.sidebar.selectbox[1].select("10-year Treasury yield").run()
    at.sidebar.selectbox[2].select("After 5 trading days").run()
    assert not at.exception


def test_typed_mode_example_button_runs_a_question(monkeypatch, col):
    at = _app(monkeypatch, col, good_llm)
    at.radio[0].set_value("Type a question").run()
    at.button(key="ex0").click().run()
    assert not at.exception
    assert any("Validated" in s.value for s in at.success)


def test_path_chart_is_drawn_when_prices_exist(monkeypatch, col):
    at = _app(monkeypatch, col, good_llm)
    at.button(key="ask_fast").click().run()
    assert not at.exception
    assert len(at.get("vega_lite_chart")) == 3
    assert any("Colour key" in m.value for m in at.markdown)


def test_repeating_a_question_uses_the_cache(monkeypatch, col):
    calls = []

    def counting(system, user):
        calls.append(1)
        return good_llm(system, user)

    at = _app(monkeypatch, col, counting)
    at.button(key="ask_ai").click().run()
    at.button(key="ask_ai").click().run()
    assert not at.exception and len(calls) == 1
    assert any("cache" in c.value for c in at.caption)
