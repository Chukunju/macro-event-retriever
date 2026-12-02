import json

import pytest

from src import config
from src.generation.answer import generate_answer
from src.generation.context import stats_block
from src.generation.llm import gemini_llm
from src.generation.prompt import SYSTEM_PROMPT, build_user_message
from src.retrieval.query_parser import ParsedQuery
from src.retrieval.retriever import Precedent, RetrievalResult


def _prec(eid, spy0, spy5, spy20, y0, y5, y20):
    meta = {"event_id": eid, "SPY_d0_pct": spy0, "SPY_d5_pct": spy5, "SPY_d20_pct": spy20,
            "US10Y_d0_bp": y0, "US10Y_d5_bp": y5, "US10Y_d20_bp": y20}
    return Precedent(eid, 0.8, 0.8, f"[{eid}] CPI inflation report. Market reaction: SPY day 0 {spy0:+.2f}%", meta)


def _result(relaxed=None, recent=False):
    precs = [_prec("CPI-A", -0.5, 3.0, 10.0, -5.0, 8.0, -17.0),
             _prec("CPI-B", -2.0, -8.0, -4.0, 11.0, 19.0, -9.0),
             _prec("CPI-C", 0.5, 1.0, -10.0, -5.5, 6.0, 14.0)]
    parsed = ParsedQuery(text="q", event_type="CPI", surprise_label="hot", fed_regime="hiking", recent=recent)
    return RetrievalResult(parsed=parsed, exact_matches=3, relaxed=relaxed or [], precedents=precs)


class FakeLLM:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def __call__(self, system, user):
        self.calls.append((system, user))
        return self.text


def test_stats_block_is_computed_by_code():
    s = stats_block(_result().precedents)
    assert "S&P 500 (SPY), day 0: median -0.50%, range -2.00% to +0.50%; up in 1 of 3 events" in s
    assert "10-year Treasury yield, day 0: median -5.0 bp, range -5.5 bp to +11.0 bp; up in 1 of 3 events" in s
    assert "retrieved events only" in s


def test_user_message_contains_records_and_notes():
    msg = build_user_message("How did markets react?", _result(relaxed=["fed_regime"], recent=True))
    for eid in ("CPI-A", "CPI-B", "CPI-C"):
        assert f"<record>\n[{eid}]" in msg
    assert "relaxed" in msg and "dropped: fed_regime" in msg
    assert "most recent matches, newest first" in msg
    assert "3 event(s) in the database satisfy the filters" in msg


def test_system_prompt_enforces_grounding_rules():
    for phrase in ("ONLY the records", "square brackets", "Do not round", "not analysts' consensus"):
        assert phrase in SYSTEM_PROMPT


def test_generate_answer_parses_fenced_json_and_sends_prompt():
    payload = {"summary": "Stocks fell on day 0 [CPI-A].", "cited_events": ["CPI-A"], "limitations": "Small sample."}
    fake = FakeLLM("```json\n" + json.dumps(payload) + "\n```")
    out = generate_answer("q", _result(), llm=fake)
    assert out["summary"].startswith("Stocks fell") and out["cited_events"] == ["CPI-A"]
    assert out["retrieved_events"] == ["CPI-A", "CPI-B", "CPI-C"]
    system, user = fake.calls[0]
    assert system == SYSTEM_PROMPT and "<record>" in user


def test_invalid_json_is_flagged_not_crashed():
    out = generate_answer("q", _result(), llm=FakeLLM("Sorry, here is prose."))
    assert out["parse_error"] is True and out["cited_events"] == []


def test_no_precedents_skips_the_llm():
    empty = RetrievalResult(parsed=ParsedQuery(text="q"), exact_matches=0)
    fake = FakeLLM("{}")
    out = generate_answer("q", empty, llm=fake)
    assert fake.calls == [] and out["retrieved_events"] == []


def test_missing_gemini_key_raises_clear_error(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        gemini_llm("s", "u")


def test_numeric_targets_are_described_as_preferences_not_filters():
    r = _result()
    r.parsed.target_bp = 75.0
    msg = build_user_message("q", r)
    assert "preferred values = size about 75 bp" in msg and "not to filter" in msg


from src.generation.context import stats_for


def test_stats_cover_all_matches_when_no_numeric_targets():
    r = _result()
    r.all_matches = [{"SPY_d0_pct": v} for v in (-3.0, -1.0, 1.0, 2.0, 4.0, 6.0)]
    s = stats_for(r)
    assert "all 6 events satisfying the filters" in s and "median +1.50%" in s


def test_stats_stay_on_shown_events_for_recent_or_targets():
    r = _result(recent=True)
    r.all_matches = [{"SPY_d0_pct": v} for v in (-3.0, 1.0, 2.0, 4.0)]
    assert "retrieved events only" in stats_for(r)
    r2 = _result()
    r2.parsed.target_bp = 75.0
    r2.all_matches = r.all_matches
    assert "retrieved events only" in stats_for(r2)
