import numpy as np
import pandas as pd
from src.features.reactions import measure_reaction
from src.features.events import build_cpi_events


def _prices(n=120, start="2024-01-01", seed=0):
    idx = pd.bdate_range(start, periods=n)
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.005, n)), index=idx)


def test_day0_and_window_are_measured_from_prior_close():
    s = _prices()
    r = measure_reaction(s, s.index[70], "pct")
    assert abs(r["d0"] - (s.iloc[70] / s.iloc[69] - 1) * 100) < 1e-9
    assert abs(r["d5"] - (s.iloc[75] / s.iloc[69] - 1) * 100) < 1e-9


def test_event_on_closed_day_uses_next_trading_day():
    s = _prices()
    i = next(k for k in range(60, 100) if s.index[k].day_of_week == 4)
    saturday = s.index[i] + pd.Timedelta(days=1)
    r = measure_reaction(s, saturday, "pct")
    assert abs(r["d0"] - (s.iloc[i + 1] / s.iloc[i] - 1) * 100) < 1e-9


def test_yield_move_is_in_basis_points():
    s = pd.Series([4.0, 4.0, 4.1], index=pd.bdate_range("2024-01-01", periods=3))
    r = measure_reaction(s, s.index[2], "bp")
    assert abs(r["d0"] - 10.0) < 1e-6


def test_z_score_ignores_data_after_event():
    s = _prices()
    i = 80
    r1 = measure_reaction(s, s.index[i], "pct")
    s2 = s.copy()
    s2.iloc[i + 1:] = 50.0
    r2 = measure_reaction(s2, s2.index[i], "pct")
    assert r1["z"] == r2["z"] and r1["d0"] == r2["d0"]
    assert r1["d5"] != r2["d5"]


def test_event_before_series_start_is_missing():
    s = _prices()
    r = measure_reaction(s, s.index[0] - pd.Timedelta(days=10), "pct")
    assert np.isnan(r["d0"]) and np.isnan(r["z"])


def test_cpi_surprise_uses_only_past_releases():
    n = 30
    ref = pd.date_range("2019-12-01", periods=n, freq="MS")
    mom = np.linspace(0.1, 0.4, n)
    value = 100 * np.cumprod(1 + mom / 100)
    cpi = pd.DataFrame({
        "release_date": ref + pd.Timedelta(days=45),
        "ref_month": ref,
        "value": value,
        "prior_value": np.r_[100.0, value[:-1]],
        "mom_pct": mom,
    })
    fed = pd.DataFrame({"date": pd.date_range("2019-01-01", "2023-01-01", freq="D"), "target_rate": 1.0})

    a = build_cpi_events(cpi, fed)
    assert abs(a.loc[20, "surprise_pp"] - (mom[20] - mom[14:20].mean())) < 1e-12

    cpi2 = cpi.copy()
    cpi2.loc[21:, "mom_pct"] = 9.9
    b = build_cpi_events(cpi2, fed)
    assert a.loc[20, "surprise_pp"] == b.loc[20, "surprise_pp"]
    assert a.loc[20, "fed_regime"] == "steady"
