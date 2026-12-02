import pandas as pd
from src import config

ev = pd.read_parquet(config.PROCESSED_DIR / "events.parquet")
ev["weekday"] = ev["event_date"].dt.day_name().str[:3]
cols = ["event_id", "weekday", "change_bp", "SPY_d0_pct", "SPY_z"]

f = ev[ev.event_type == "FOMC"]
print("== 2022 Fed hikes ==")
print(f[f.event_date.dt.year == 2022][cols].round(2).to_string(index=False))
print("\n== March 2020 ==")
print(f[(f.event_date >= "2020-03-01") & (f.event_date <= "2020-03-31")][cols].round(2).to_string(index=False))

c = ev[ev.event_id == "CPI-2022-07-13"]
print("\n== July 2022 CPI ==")
print(c[["event_id", "cpi_mom_pct", "cpi_yoy_pct", "surprise_pp", "surprise_label", "fed_regime", "SPY_d0_pct", "US10Y_d0_bp"]].round(2).to_string(index=False))

print("\n== 2007-2008 (before the range era, dates should be unchanged) ==")
print(f[(f.event_date >= "2007-01-01") & (f.event_date <= "2008-12-31")][cols].round(2).to_string(index=False))
