from types import SimpleNamespace as NS

from src.generation.tools import EventTools, tool_specs


def _parsed():
    return NS(event_type="FOMC", surprise_label=None, fed_regime=None, direction="hike",
              target_bp=None, target_yoy=None, target_mom=None)


def _result(rows, total):
    return NS(precedents=[NS(event_id=i, metadata=m, context_text=f"[{i}] record") for i, m in rows],
              exact_matches=total, relaxed=False, parsed=_parsed())


A = [("FOMC-2022-06-15", {"SPY_d0_pct": 1.0, "US10Y_d0_bp": -8.8}),
     ("FOMC-2022-09-21", {"SPY_d0_pct": -2.0, "US10Y_d0_bp": -6.1}),
     ("FOMC-2022-11-02", {"SPY_d0_pct": 3.0, "US10Y_d0_bp": 0.7})]
B = [("FOMC-2008-10-08", {"SPY_d0_pct": -4.0, "US10Y_d0_bp": 2.0}),
     ("FOMC-2008-12-16", {"SPY_d0_pct": 1.0, "US10Y_d0_bp": -12.0})]


def fake_retrieve(query, col, emb, k=5):
    return _result(A, 41) if "hike" in query else _result(B, 9)


def tools():
    meta = dict(A + B)
    return EventTools(retrieve_fn=fake_retrieve, meta_loader=lambda ids: {i: meta[i] for i in ids if i in meta})


def test_search_separates_total_from_shown():
    t = tools()
    out = t.call("search_events", {"query": "Fed hike", "k": 3})
    assert out["n_matching_events"] == 41 and out["n_shown"] == 3
    assert "FOMC-2022-06-15" in t.seen


def test_stats_are_computed_in_code():
    out = tools().call("get_reaction_stats", {"event_ids": [i for i, _ in A]})
    s = out["stats"]["SPY_d0"]
    assert (s["n"], s["median"], s["min"], s["max"], s["up"]) == (3, 1.0, -2.0, 3.0, 2)
    assert out["stats"]["US10Y_d0"]["median"] == -6.1 and out["stats"]["US10Y_d0"]["unit"] == "bp"


def test_stats_report_unknown_ids():
    out = tools().call("get_reaction_stats", {"event_ids": ["FOMC-2022-06-15", "NOPE"]})
    assert out["missing"] == ["NOPE"] and out["stats_cover_n"] == 1


def test_invalid_arguments_return_error_not_exception():
    assert "error" in tools().call("search_events", {"query": "Fed hike", "k": 99})


def test_unknown_tool_returns_error():
    assert "error" in tools().call("drop_table", {})


def test_compare_difference_of_medians():
    out = tools().call("compare_situations", {"situation_a": "Fed hike", "situation_b": "emergency cut"})
    assert out["median_difference"]["SPY_d0"]["median_a_minus_b"] == 2.5
    assert out["median_difference"]["US10Y_d0"]["median_a_minus_b"] == -1.1
    assert out["a"]["stats_cover_n"] == 3 and out["b"]["n_matching_events"] == 9


def test_tool_specs_have_schemas():
    specs = tool_specs()
    assert {s["name"] for s in specs} == {"search_events", "get_reaction_stats", "compare_situations"}
    assert all("properties" in s["parameters"] for s in specs)

ALL4 = A + [("FOMC-2022-12-14", {"SPY_d0_pct": 5.0, "US10Y_d0_bp": 1.0})]


def _p(**kw):
    d = dict(event_type="FOMC", surprise_label=None, fed_regime=None, direction="hike",
             target_bp=None, target_yoy=None, target_mom=None, recent=False)
    d.update(kw)
    return NS(**d)


def _mk(**kw):
    def fn(query, col, emb, k=5):
        return NS(precedents=[NS(event_id=i, metadata=m, context_text=f"[{i}] record") for i, m in A[:k]],
                  exact_matches=41, relaxed=False, parsed=_p(**kw), all_matches=[m for _, m in ALL4])
    return EventTools(retrieve_fn=fn, meta_loader=lambda ids: {})


def test_stats_cover_all_matches_by_default():
    out = _mk().call("search_events", {"query": "Fed hike", "k": 2})
    assert out["n_shown"] == 2 and out["stats_scope"] == "all_matching"
    s = out["stats"]["SPY_d0"]
    assert (s["n"], s["median"], s["up"]) == (4, 2.0, 3)


def test_recent_questions_use_shown_events_only():
    out = _mk(recent=True).call("search_events", {"query": "latest Fed hike", "k": 2})
    assert out["stats_scope"] == "shown_only" and out["stats"]["SPY_d0"]["n"] == 2


def test_numeric_target_questions_use_shown_events_only():
    out = _mk(target_bp=75.0).call("search_events", {"query": "Fed hike 75 basis points", "k": 2})
    assert out["stats_scope"] == "shown_only"


def test_compare_uses_all_matches_per_side_and_reports_units():
    out = _mk().call("compare_situations", {"situation_a": "Fed hike", "situation_b": "Fed hike again", "k": 3})
    assert out["a"]["stats_scope"] == "all_matching" and out["a"]["stats_cover_n"] == 4
    assert out["median_difference"]["SPY_d0"]["unit"] == "pct"


def _mk_years():
    metas = [{"year": 2008, "SPY_d0_pct": -1.0}, {"year": 2008, "SPY_d0_pct": 3.0}, {"year": 2019, "SPY_d0_pct": 0.5}]

    def fn(query, col, emb, k=5):
        return NS(precedents=[NS(event_id=i, metadata=m, context_text=f"[{i}] record") for i, m in A[:k]],
                  exact_matches=3, relaxed=False, parsed=_p(), all_matches=metas)
    return EventTools(retrieve_fn=fn, meta_loader=lambda ids: {})


def test_year_in_query_restricts_statistics_to_that_year():
    out = _mk_years().call("search_events", {"query": "rate cuts in 2008", "k": 2})
    assert out["stats_scope"] == "all_matching_in_years" and out["requested_years"] == [2008]
    assert out["n_matching_in_years"] == 2 and out["n_matching_events"] == 3
    assert out["stats"]["SPY_d0"]["n"] == 2 and out["stats"]["SPY_d0"]["median"] == 1.0


def test_year_range_is_expanded():
    out = _mk_years().call("search_events", {"query": "cuts between 2008 and 2019", "k": 2})
    assert out["requested_years"][0] == 2008 and out["requested_years"][-1] == 2019
    assert out["n_matching_in_years"] == 3


def test_no_year_leaves_scope_unchanged():
    out = _mk_years().call("search_events", {"query": "rate cuts", "k": 2})
    assert out["stats_scope"] == "all_matching" and out["n_matching_in_years"] is None
