import numpy as np
import pandas as pd
from src.features.reactions import measure_reaction, KIND, WINDOWS

SURPRISE_BAND = 0.10
RANGE_ERA_START = pd.Timestamp("2008-12-16")


def build_cpi_events(cpi: pd.DataFrame, fed: pd.DataFrame) -> pd.DataFrame:
    c = cpi.sort_values("release_date").reset_index(drop=True).copy()

    c["trailing_mom"] = c["mom_pct"].shift(1).rolling(6).mean()
    c["surprise_pp"] = c["mom_pct"] - c["trailing_mom"]
    c["surprise_label"] = np.select(
        [c["surprise_pp"] > SURPRISE_BAND, c["surprise_pp"] < -SURPRISE_BAND],
        ["hot", "cold"],
        default="inline",
    )
    c.loc[c["surprise_pp"].isna(), "surprise_label"] = None

    by_month = c.set_index("ref_month")["value"]
    year_ago = (c["ref_month"] - pd.DateOffset(months=12)).map(by_month)
    c["yoy_pct"] = (c["value"].to_numpy() / year_ago.to_numpy() - 1) * 100

    fed_s = fed.set_index("date")["target_rate"].sort_index()
    c["fed_target"] = [fed_s.asof(d) for d in c["release_date"]]
    six_months_ago = [fed_s.asof(d - pd.Timedelta(days=182)) for d in c["release_date"]]
    c["fed_chg_6m"] = c["fed_target"] - np.array(six_months_ago, dtype=float)
    c["fed_regime"] = np.select(
        [c["fed_chg_6m"] >= 0.25, c["fed_chg_6m"] <= -0.25],
        ["hiking", "cutting"],
        default="steady",
    )
    c.loc[c["fed_chg_6m"].isna(), "fed_regime"] = None

    return pd.DataFrame({
        "event_id": "CPI-" + c["release_date"].dt.strftime("%Y-%m-%d"),
        "event_type": "CPI",
        "event_date": c["release_date"],
        "ref_month": c["ref_month"],
        "cpi_mom_pct": c["mom_pct"],
        "cpi_yoy_pct": c["yoy_pct"],
        "surprise_pp": c["surprise_pp"],
        "surprise_label": c["surprise_label"],
        "fed_target": c["fed_target"],
        "fed_regime": c["fed_regime"],
    })


def build_fomc_events(fed: pd.DataFrame, cpi_events: pd.DataFrame) -> pd.DataFrame:
    f = fed.sort_values("date").reset_index(drop=True).copy()
    f["chg"] = f["target_rate"].diff()
    ch = f[f["chg"].fillna(0) != 0].copy()

    announce = ch["date"].where(ch["date"] <= RANGE_ERA_START, ch["date"] - pd.Timedelta(days=1))

    ev = pd.DataFrame({
        "event_id": "FOMC-" + announce.dt.strftime("%Y-%m-%d"),
        "event_type": "FOMC",
        "event_date": announce.to_numpy(),
        "effective_date": ch["date"].to_numpy(),
        "change_bp": (ch["chg"] * 100).to_numpy(),
        "direction": np.where(ch["chg"] > 0, "hike", "cut"),
        "fed_target": ch["target_rate"].to_numpy(),
    })

    cy = (cpi_events[["event_date", "cpi_yoy_pct"]]
          .dropna().sort_values("event_date")
          .rename(columns={"cpi_yoy_pct": "latest_cpi_yoy_pct"}))
    return pd.merge_asof(ev.sort_values("event_date"), cy, on="event_date", direction="backward")


def add_reactions(events: pd.DataFrame, mkt: pd.DataFrame) -> pd.DataFrame:
    px = mkt.set_index("date").sort_index()
    rows = []
    for d in events["event_date"]:
        row = {}
        for asset, kind in KIND.items():
            r = measure_reaction(px[asset], d, kind)
            for k in WINDOWS:
                row[f"{asset}_d{k}_{kind}"] = r[f"d{k}"]
            row[f"{asset}_z"] = r["z"]
        rows.append(row)
    return pd.concat([events.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def build_event_table(cpi: pd.DataFrame, fed: pd.DataFrame, mkt: pd.DataFrame) -> pd.DataFrame:
    cpi = cpi.copy()
    fed = fed.copy()
    mkt = mkt.copy()
    cpi["release_date"] = pd.to_datetime(cpi["release_date"]).astype("datetime64[ns]")
    cpi["ref_month"] = pd.to_datetime(cpi["ref_month"]).astype("datetime64[ns]")
    fed["date"] = pd.to_datetime(fed["date"]).astype("datetime64[ns]")
    mkt["date"] = pd.to_datetime(mkt["date"]).astype("datetime64[ns]")

    cpi_ev = build_cpi_events(cpi, fed)
    fomc_ev = build_fomc_events(fed, cpi_ev)
    ev = pd.concat([cpi_ev, fomc_ev], ignore_index=True)
    ev = ev.sort_values(["event_date", "event_type"]).reset_index(drop=True)
    return add_reactions(ev, mkt)
