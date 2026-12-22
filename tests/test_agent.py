import json
from types import SimpleNamespace as NS

from src.generation.agent import run_agent
from src.generation.agent_gemini import _clean
from src.generation.tools import EventTools, tool_specs

A = [("FOMC-2022-06-15", {"SPY_d0_pct": 1.0, "US10Y_d0_bp": -8.8}),
     ("FOMC-2022-09-21", {"SPY_d0_pct": -2.0, "US10Y_d0_bp": -6.1})]


def fake_retrieve(query, col, emb, k=5):
    parsed = NS(event_type="FOMC", surprise_label=None, fed_regime=None, direction="hike",
                target_bp=None, target_yoy=None, target_mom=None)
    return NS(precedents=[NS(event_id=i, metadata=m, context_text=f"[{i}] record") for i, m in A],
              exact_matches=41, relaxed=False, parsed=parsed)


def tools():
    return EventTools(retrieve_fn=fake_retrieve, meta_loader=lambda ids: {})


def final(value=1.0):
    return json.dumps({"summary": "The S&P 500 moved +1.00% on the day [FOMC-2022-06-15].",
                       "cited_events": ["FOMC-2022-06-15"], "limitations": "",
                       "claims": [{"event_id": "FOMC-2022-06-15", "metric": "SPY", "window": "d0", "value": value}]})


SEARCH = ("", [("search_events", {"query": "Fed hike", "k": 2})], None)


class Script:
    def __init__(self, items):
        self.items, self.calls = list(items), []

    def __call__(self, system, messages, allow_tools):
        self.calls.append((list(messages), allow_tools))
        item = self.items.pop(0)
        return item if isinstance(item, tuple) else (item, [], None)


def run(script, **kw):
    return run_agent("q", script, tools(), use_base_validator=False, **kw)


def test_search_then_answer_verifies():
    r = run(Script([SEARCH, final()]))
    assert r["verified"] and r["attempts"] == 1 and r["tool_calls"][0]["name"] == "search_events"


def test_wrong_claim_is_fed_back_and_fixed():
    s = Script([SEARCH, final(3.0), final(1.0)])
    r = run(s)
    assert r["verified"] and r["attempts"] == 2
    assert "stated +3" in s.calls[2][0][-1]["text"]


def test_answering_without_any_tool_fails_then_recovers():
    r = run(Script([final(), SEARCH, final()]))
    assert r["verified"] and r["attempts"] == 2
    assert r["first_attempt"]["no_tool"]


def test_tool_rounds_are_capped():
    s = Script([SEARCH, SEARCH, final()])
    r = run(s, max_tool_rounds=2)
    assert [c[1] for c in s.calls] == [True, True, False] and r["tool_rounds"] == 2


def test_invalid_tool_arguments_are_logged_not_fatal():
    bad = ("", [("search_events", {"query": "x", "k": 99})], None)
    r = run(Script([bad, SEARCH, final()]))
    assert r["tool_calls"][0]["error"] is True and r["verified"]


def test_schema_is_cleaned_for_gemini():
    for s in tool_specs():
        c = _clean(s["parameters"])
        assert c["type"] == "OBJECT" and "title" not in c
        assert all("default" not in p and "title" not in p for p in c["properties"].values())

def final_scoped():
    d = json.loads(final())
    d["summary"] += " This holds across all matching events [FOMC-2022-06-15]."
    return json.dumps(d)


def test_scope_overreach_is_flagged_and_retried():
    r = run(Script([SEARCH, final_scoped(), final()]))
    assert r["verified"] and r["attempts"] == 2 and r["first_attempt"]["counts"]


def tools_all():
    allm = A + [("FOMC-2022-12-14", {"SPY_d0_pct": 5.0})]
    parsed = NS(event_type="FOMC", surprise_label=None, fed_regime=None, direction="hike",
                target_bp=None, target_yoy=None, target_mom=None, recent=False)

    def fn(query, col, emb, k=5):
        return NS(precedents=[NS(event_id=i, metadata=m, context_text=f"[{i}] record") for i, m in A],
                  exact_matches=41, relaxed=False, parsed=parsed, all_matches=[m for _, m in allm])
    return EventTools(retrieve_fn=fn, meta_loader=lambda ids: {})


def test_scope_phrase_allowed_when_statistics_cover_all_matches():
    r = run_agent("q", Script([SEARCH, final_scoped()]), tools_all(), use_base_validator=False)
    assert r["verified"] and r["attempts"] == 1


from src.generation.agent import validator_source
from src.generation.validator import _allowed_sets, _ungrounded


def test_window_labels_are_not_flagged_as_ungrounded_numbers():
    allowed = _allowed_sets(validator_source(['{"median": 1.0}']))
    assert _ungrounded("The median day-0 move was +1.00% over 5 trading days and 20 trading days.", allowed) == []


def test_invented_numbers_are_still_flagged():
    allowed = _allowed_sets(validator_source(['{"median": 1.0}']))
    assert _ungrounded("The median move was +7.77%.", allowed)


from src.generation.agent import _checks


def test_autocite_attaches_ids_to_grounded_uncited_sentence():
    t = tools()
    t.seen = dict(A)
    text = json.dumps({"summary": "The database holds 41 matching events.", "cited_events": [], "limitations": "", "claims": []})
    src = ['{"n_matching_events": 41}']
    ans, s, c, b, n, fixed = _checks(text, t, src, {41}, True, False, autocite=True)
    assert fixed and "[FOMC-2022-06-15]" in ans.summary
    ans, s, c, b, n, fixed = _checks(text, t, src, {41}, True, False, autocite=False)
    assert fixed == []


from src.generation.agent import _totals


def test_totals_include_the_in_year_count():
    assert _totals("search_events", {"n_matching_events": 34, "n_matching_in_years": 7}) == {34, 7}


def test_asset_names_with_digits_are_not_flagged():
    allowed = _allowed_sets(validator_source(['{"median": 1.0}']))
    assert _ungrounded("The median S&P 500 move and the 10-year yield differed.", allowed) == []
