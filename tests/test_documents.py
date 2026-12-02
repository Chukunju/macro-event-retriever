import json
import numpy as np
import pandas as pd
from src.features.documents import build_documents


def _events():
    return pd.DataFrame([
        {"event_id": "CPI-2022-07-13", "event_type": "CPI",
         "event_date": pd.Timestamp("2022-07-13"), "ref_month": pd.Timestamp("2022-06-01"),
         "cpi_mom_pct": 1.32, "cpi_yoy_pct": 8.98, "surprise_pp": 0.58,
         "surprise_label": "hot", "fed_target": 1.75, "fed_regime": "hiking",
         "SPY_d0_pct": -0.53, "SPY_z": -0.4, "SPY_d5_pct": 1.9, "SPY_d20_pct": 8.1,
         "US10Y_d0_bp": -5.4, "US10Y_d5_bp": -12.0, "US10Y_d20_bp": -20.0,
         "GOLD_d0_pct": np.nan},
        {"event_id": "FOMC-2022-03-16", "event_type": "FOMC",
         "event_date": pd.Timestamp("2022-03-16"), "change_bp": 25.0,
         "direction": "hike", "fed_target": 0.5, "latest_cpi_yoy_pct": 7.9,
         "SPY_d0_pct": 2.22, "SPY_z": 1.68},
        {"event_id": "CPI-2000-01-14", "event_type": "CPI",
         "event_date": pd.Timestamp("2000-01-14"), "ref_month": pd.Timestamp("1999-12-01"),
         "cpi_mom_pct": 0.3, "cpi_yoy_pct": np.nan, "surprise_pp": np.nan,
         "surprise_label": None, "fed_target": 5.5, "fed_regime": None},
    ])


def test_retrieval_text_describes_situation_not_outcome():
    d = {x["event_id"]: x for x in build_documents(_events())}
    t = d["CPI-2022-07-13"]["retrieval_text"]
    assert "hotter than the recent trend" in t and "rate-hiking" in t
    assert "SPY" not in t and "S&P" not in t and "bp" not in t


def test_context_text_has_id_and_exact_numbers():
    d = {x["event_id"]: x for x in build_documents(_events())}
    c = d["CPI-2022-07-13"]["context_text"]
    assert c.startswith("[CPI-2022-07-13]")
    assert "-0.53%" in c and "(z=-0.4)" in c and "-5.4 bp" in c
    assert "gold" not in c


def test_missing_values_never_leak_into_text_or_metadata():
    docs = build_documents(_events())
    for x in docs:
        assert "nan" not in x["context_text"].lower()
        assert "None" not in x["context_text"]
        assert all(v is not None and v == v for v in x["metadata"].values())
        json.dumps(x)
    first = {x["event_id"]: x for x in docs}["CPI-2000-01-14"]
    assert "Monthly CPI was +0.30%." in first["retrieval_text"]


def test_fomc_text_and_metadata():
    d = {x["event_id"]: x for x in build_documents(_events())}["FOMC-2022-03-16"]
    assert "raised its target rate by 25 basis points to 0.50%" in d["retrieval_text"]
    assert d["metadata"]["event_type"] == "FOMC" and d["metadata"]["year"] == 2022
