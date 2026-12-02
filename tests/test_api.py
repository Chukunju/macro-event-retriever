import re

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import main, service
from src.features.documents import build_documents
from src.retrieval.embedder import HashEmbedder
from src.retrieval.index import build_index


def _cpi(day, label, regime, mom, yoy, spy):
    return {"event_id": f"CPI-{day}", "event_type": "CPI", "event_date": pd.Timestamp(day),
            "ref_month": pd.Timestamp(day) - pd.DateOffset(months=1),
            "cpi_mom_pct": mom, "cpi_yoy_pct": yoy,
            "surprise_pp": {"hot": 0.3, "cold": -0.3, "inline": 0.0}[label],
            "surprise_label": label, "fed_target": 2.0, "fed_regime": regime,
            "SPY_d0_pct": spy, "SPY_z": spy}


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
        _cpi("2023-08-10", "cold", "hiking", 0.1, 3.7, 0.1),
        _fomc("2022-03-16", "hike", 25, 7.9),
        _fomc("2022-06-15", "hike", 75, 8.6),
    ])
    return build_index(build_documents(ev), HashEmbedder(), tmp_path_factory.mktemp("chroma"))


def good_llm(system, user):
    eid = re.search(r"\[((?:CPI|FOMC)-\d{4}-\d{2}-\d{2})\]", user).group(1)
    val = re.search(r"day 0 ([+-]\d+\.\d+)%", user).group(1)
    return ('{"summary": "The S&P 500 moved %s%% on day 0 [%s].", "cited_events": ["%s"], '
            '"limitations": "Small sample."}' % (val, eid, eid))


def broken_llm(system, user):
    raise RuntimeError("503 UNAVAILABLE everything is down")


def _client(col, llm):
    main._resources = main.Resources(col, HashEmbedder(), llm)
    return TestClient(main.app)


def test_health_reports_event_count(col):
    r = _client(col, good_llm).get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "events": 8}


def test_ask_returns_validated_answer_and_audit_tables(col):
    r = _client(col, good_llm).post("/ask", json={"question": "CPI came in hot while the Fed was hiking", "k": 3})
    body = r.json()
    assert r.status_code == 200
    assert body["answer"]["validation"]["ok"] is True
    assert set(body["answer"]["cited_events"]) <= {p["event_id"] for p in body["precedents"]}
    assert body["exact_matches"] == 4 and len(body["matches"]) == 4 and len(body["precedents"]) == 3
    assert all("context_text" not in m for m in body["matches"])
    assert all(p["context_text"].startswith(f"[{p['event_id']}]") for p in body["precedents"])
    assert "event type CPI" in body["interpreted"]["filters"]


def test_retrieve_only_makes_no_llm_call(col):
    def must_not_run(system, user):
        raise AssertionError("LLM should not be called")
    r = _client(col, must_not_run).post("/ask", json={"question": "Fed hiked rates by 75 basis points",
                                                      "with_answer": False})
    body = r.json()
    assert r.status_code == 200 and body["answer"] is None and body["answer_error"] is None
    assert body["precedents"][0]["change_bp"] == 75


def test_llm_failure_still_returns_the_retrieved_events(col):
    r = _client(col, broken_llm).post("/ask", json={"question": "CPI came in hot while the Fed was hiking"})
    body = r.json()
    assert r.status_code == 200 and body["answer"] is None
    assert "RuntimeError" in body["answer_error"] and len(body["precedents"]) > 0


def test_bad_input_is_rejected(col):
    client = _client(col, good_llm)
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question here", "k": 99}).status_code == 422


def test_service_matches_are_sorted_by_date(col):
    out = service.ask("CPI came in hot", 3, col, HashEmbedder(), good_llm, with_answer=False)
    dates = [m["event_date"] for m in out["matches"]]
    assert dates == sorted(dates)
