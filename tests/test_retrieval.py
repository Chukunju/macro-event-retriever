import numpy as np
import pandas as pd
import pytest

from src.features.documents import build_documents
from src.retrieval.embedder import HashEmbedder
from src.retrieval.index import build_index
from src.retrieval.query_parser import parse_query
from src.retrieval.retriever import retrieve


def _cpi(day, label, regime, mom, yoy, spy):
    return {"event_id": f"CPI-{day}", "event_type": "CPI", "event_date": pd.Timestamp(day),
            "ref_month": pd.Timestamp(day) - pd.DateOffset(months=1),
            "cpi_mom_pct": mom, "cpi_yoy_pct": yoy,
            "surprise_pp": {"hot": 0.3, "cold": -0.3, "inline": 0.0}[label],
            "surprise_label": label, "fed_target": 2.0, "fed_regime": regime,
            "SPY_d0_pct": spy, "SPY_z": spy / 1.0}


def _fomc(day, direction, bp, yoy):
    return {"event_id": f"FOMC-{day}", "event_type": "FOMC", "event_date": pd.Timestamp(day),
            "change_bp": bp if direction == "hike" else -bp, "direction": direction,
            "fed_target": 2.0, "latest_cpi_yoy_pct": yoy, "SPY_d0_pct": 0.5, "SPY_z": 0.5}


@pytest.fixture(scope="module")
def col(tmp_path_factory):
    ev = pd.DataFrame([
        _cpi("2021-06-10", "hot", "steady", 0.9, 5.0, -0.3),
        _cpi("2022-03-10", "hot", "hiking", 0.8, 7.9, -0.2),
        _cpi("2022-06-10", "hot", "hiking", 1.1, 8.6, -2.9),
        _cpi("2022-07-13", "hot", "hiking", 1.3, 9.0, -0.5),
        _cpi("2023-02-14", "hot", "hiking", 0.5, 6.4, -1.4),
        _cpi("2020-05-12", "hot", "cutting", 0.4, 0.3, 1.2),
        _cpi("2022-10-13", "cold", "hiking", 0.2, 8.2, -2.4),
        _cpi("2023-08-10", "cold", "hiking", 0.1, 3.7, 0.1),
        _cpi("2019-05-10", "inline", "steady", 0.2, 2.0, 0.4),
        _fomc("2022-03-16", "hike", 25, 7.9),
        _fomc("2022-06-15", "hike", 75, 8.6),
        _fomc("2022-11-02", "hike", 75, 7.7),
        _fomc("2020-03-03", "cut", 50, 2.3),
    ])
    docs = build_documents(ev)
    path = tmp_path_factory.mktemp("chroma")
    return build_index(docs, HashEmbedder(), path)


def test_hash_embedder_is_unit_norm():
    v = HashEmbedder().encode(["CPI came in hot", "Fed cut rates"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)


def test_parse_cpi_query():
    p = parse_query("How did the market react the last time CPI came in hot while the Fed was hiking?")
    assert (p.event_type, p.surprise_label, p.fed_regime, p.recent) == ("CPI", "hot", "hiking", True)


def test_parse_fomc_query_with_size():
    p = parse_query("What happened when the Fed hiked rates by 75 basis points?")
    assert (p.event_type, p.direction, p.target_bp) == ("FOMC", "hike", 75.0)
    assert p.surprise_label is None and p.fed_regime is None


def test_parse_numeric_and_label_only():
    p = parse_query("CPI was cooler than expected with inflation above 3%")
    assert p.surprise_label == "cold" and p.target_yoy == 3.0
    p2 = parse_query("inflation came in hot")
    assert p2.event_type == "CPI" and p2.surprise_label == "hot"
    assert parse_query("Fed cut rates when inflation was 3%").event_type == "FOMC"


def test_filters_are_respected(col):
    r = retrieve("CPI came in hot while the Fed was hiking", col, HashEmbedder(), k=3)
    assert r.relaxed == [] and r.exact_matches == 4
    for p in r.precedents:
        m = p.metadata
        assert (m["event_type"], m["surprise_label"], m["fed_regime"]) == ("CPI", "hot", "hiking")
        assert p.context_text.startswith(f"[{p.event_id}]")


def test_relaxation_is_reported(col):
    r = retrieve("CPI came in hot while the Fed was cutting", col, HashEmbedder(), k=3)
    assert r.exact_matches == 1 and r.relaxed == ["fed_regime"]
    assert len(r.precedents) == 3
    assert all(p.metadata["surprise_label"] == "hot" for p in r.precedents)
    assert "CPI-2020-05-12" in [p.event_id for p in r.precedents]


def test_last_time_returns_most_recent_matches(col):
    r = retrieve("the last time CPI came in hot", col, HashEmbedder(), k=3)
    dates = [p.metadata["event_date"] for p in r.precedents]
    assert dates == sorted(dates, reverse=True)
    assert [p.event_id for p in r.precedents] == ["CPI-2023-02-14", "CPI-2022-07-13", "CPI-2022-06-10"]


def test_numeric_target_ranks_closest_size_first(col):
    r = retrieve("Fed hiked rates by 75 basis points", col, HashEmbedder(), k=3)
    assert all(p.metadata["direction"] == "hike" for p in r.precedents)
    assert abs(r.precedents[0].metadata["change_bp"]) == 75
    assert abs(r.precedents[-1].metadata["change_bp"]) == 25


def test_numeric_inflation_target(col):
    r = retrieve("CPI came in hot with inflation around 9%", col, HashEmbedder(), k=2)
    assert r.precedents[0].event_id == "CPI-2022-07-13"


def _doc(event_id, text, yoy):
    return {"event_id": event_id, "retrieval_text": text, "context_text": f"[{event_id}] {text}",
            "metadata": {"event_id": event_id, "event_type": "CPI", "event_date": "2022-01-01",
                         "surprise_label": "hot", "fed_regime": "hiking", "cpi_yoy_pct": yoy, "year": 2022}}


def test_numeric_target_is_not_lost_when_many_events_match(tmp_path):
    docs = [_doc(f"CPI-A{i}", "CPI hot hiking inflation report", 2.0) for i in range(40)]
    docs.append(_doc("CPI-TARGET", "CPI report alpha beta gamma delta epsilon zeta eta theta iota kappa", 9.0))
    col = build_index(docs, HashEmbedder(), tmp_path)
    r = retrieve("CPI came in hot with inflation around 9%", col, HashEmbedder(), k=3)
    assert r.precedents[0].event_id == "CPI-TARGET"
