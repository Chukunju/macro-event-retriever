import json

import numpy as np
import pandas as pd

from src.api import service
from src.features.reactions import PATH_DAYS, measure_reaction, reaction_path
from src.retrieval.embedder import HashEmbedder
from tests.test_api import col, good_llm  # noqa: F401  (col is a pytest fixture)


def toy_prices(seed=0):
    idx = pd.bdate_range("2020-01-01", "2024-12-31")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "SPY": 100 * np.cumprod(1 + rng.normal(0, 0.01, len(idx))),
        "US10Y": 3 + np.cumsum(rng.normal(0, 0.02, len(idx))),
        "DXY": 95 * np.cumprod(1 + rng.normal(0, 0.003, len(idx))),
        "GOLD": 150 * np.cumprod(1 + rng.normal(0, 0.008, len(idx))),
    }, index=idx)


def test_path_agrees_with_the_reaction_windows():
    s = toy_prices()["SPY"]
    d = s.index[400]
    path = dict(zip(PATH_DAYS, reaction_path(s, d, "pct")))
    r = measure_reaction(s, d, "pct")
    assert abs(path[0] - r["d0"]) < 1e-9 and abs(path[1] - r["d1"]) < 1e-9
    assert abs(path[5] - r["d5"]) < 1e-9 and abs(path[20] - r["d20"]) < 1e-9
    assert path[-1] == 0.0
    assert abs(path[-3] - (s.iloc[397] / s.iloc[399] - 1) * 100) < 1e-9


def test_event_on_a_closed_day_lines_up_with_the_next_trading_day():
    s = toy_prices()["SPY"]
    i = next(k for k in range(300, 400) if s.index[k].day_of_week == 4)
    saturday = s.index[i] + pd.Timedelta(days=1)
    assert reaction_path(s, saturday, "pct") == reaction_path(s, s.index[i + 1], "pct")


def test_missing_history_is_none_not_nan():
    s = toy_prices()["SPY"]
    early = reaction_path(s, s.index[2], "pct")
    assert early[PATH_DAYS.index(-5)] is None and early[PATH_DAYS.index(0)] is not None
    assert all(v is None for v in reaction_path(s, pd.Timestamp("2010-01-04"), "pct"))
    late = reaction_path(s, s.index[-3], "pct")
    assert late[PATH_DAYS.index(20)] is None


def test_service_adds_json_safe_paths(col):
    out = service.ask("CPI came in hot while the Fed was hiking", 3, col, HashEmbedder(), good_llm,
                      with_answer=False, prices=toy_prices())
    assert out["paths"]["days"][0] == -5 and out["paths"]["days"][-1] == 20
    some = next(iter(out["paths"]["SPY"].values()))
    assert len(some) == len(PATH_DAYS)
    json.dumps(out, allow_nan=False)


def test_no_prices_means_no_paths(col):
    out = service.ask("CPI came in hot", 3, col, HashEmbedder(), good_llm, with_answer=False)
    assert out["paths"] is None
