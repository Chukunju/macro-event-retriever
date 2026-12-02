import pandas as pd
from src.features.events import build_fomc_events


def _fed(changes):
    d = pd.date_range("2005-01-01", "2024-12-31", freq="D").astype("datetime64[ns]")
    s = pd.Series(1.0, index=d)
    for when, rate in changes:
        s[s.index >= pd.Timestamp(when)] = rate
    return pd.DataFrame({"date": s.index, "target_rate": s.to_numpy()})


def test_dates_are_announcement_days():
    fed = _fed([("2007-09-18", 4.75), ("2020-03-16", 0.25), ("2022-03-17", 1.5)])
    cpi_ev = pd.DataFrame({
        "event_date": pd.to_datetime(["2022-01-01"]).astype("datetime64[ns]"),
        "cpi_yoy_pct": [5.0],
    })
    out = build_fomc_events(fed, cpi_ev).set_index("effective_date")

    assert out.loc[pd.Timestamp("2007-09-18"), "event_date"] == pd.Timestamp("2007-09-18")
    assert out.loc[pd.Timestamp("2022-03-17"), "event_date"] == pd.Timestamp("2022-03-16")
    assert out.loc[pd.Timestamp("2020-03-16"), "event_date"] == pd.Timestamp("2020-03-15")
