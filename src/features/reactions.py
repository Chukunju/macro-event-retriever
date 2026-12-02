import numpy as np
import pandas as pd

WINDOWS = [0, 1, 5, 20]
VOL_LOOKBACK = 60
MIN_VOL_OBS = 30
MAX_GAP_DAYS = 5

KIND = {"SPY": "pct", "GOLD": "pct", "DXY": "pct", "US10Y": "bp"}


def _move(now, pre, kind):
    if kind == "bp":
        return (now - pre) * 100.0
    return (now / pre - 1.0) * 100.0


def measure_reaction(prices: pd.Series, event_date, kind: str, windows=WINDOWS) -> dict:
    s = prices.dropna().sort_index()
    idx = s.index
    event_date = pd.Timestamp(event_date)
    missing = {f"d{k}": np.nan for k in windows}
    missing["z"] = np.nan

    i0 = idx.searchsorted(event_date, side="left")
    if i0 == 0 or i0 >= len(idx):
        return missing
    if (idx[i0] - event_date).days > MAX_GAP_DAYS:
        return missing

    pre = s.iloc[i0 - 1]
    out = {}
    for k in windows:
        j = i0 + k
        out[f"d{k}"] = _move(s.iloc[j], pre, kind) if j < len(idx) else np.nan

    daily = s.diff() * 100.0 if kind == "bp" else s.pct_change() * 100.0
    hist = daily.iloc[max(1, i0 - VOL_LOOKBACK):i0].dropna()
    if len(hist) >= MIN_VOL_OBS and hist.std() > 0:
        out["z"] = out["d0"] / hist.std()
    else:
        out["z"] = np.nan
    return out


PATH_DAYS = list(range(-5, 21))


def reaction_path(prices: pd.Series, event_date, kind: str, days=PATH_DAYS) -> list:
    """Cumulative move from the pre-event close, for each trading day offset (0 = reaction day, -1 = pre-event close)."""
    s = prices.dropna().sort_index()
    idx = s.index
    event_date = pd.Timestamp(event_date)
    i0 = idx.searchsorted(event_date, side="left")
    if i0 == 0 or i0 >= len(idx) or (idx[i0] - event_date).days > MAX_GAP_DAYS:
        return [None] * len(days)
    pre = s.iloc[i0 - 1]
    out = []
    for k in days:
        j = i0 + k
        if k == -1:
            out.append(0.0)
        elif j < 0 or j >= len(idx):
            out.append(None)
        else:
            out.append(float(_move(s.iloc[j], pre, kind)))
    return out
