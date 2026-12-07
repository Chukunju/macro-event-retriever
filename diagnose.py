import pandas as pd
from src import config
from src.ingest.fred import _client

cpi = pd.read_parquet(config.RAW_DIR / "cpi_releases.parquet")
cpi["lag_days"] = (cpi.release_date - cpi.ref_month).dt.days

print("== our table around the gap ==")
w = cpi[(cpi.ref_month >= "2025-07-01") & (cpi.ref_month <= "2026-03-01")]
print(w[["release_date", "ref_month", "value", "prior_value", "mom_pct"]].to_string(index=False))

print("\n== raw ALFRED vintages for the same months ==")
raw = _client().get_series_all_releases(config.FRED_SERIES["CPI"])
raw["date"] = pd.to_datetime(raw["date"])
r = raw[(raw.date >= "2025-07-01") & (raw.date <= "2026-03-01")]
print(r.sort_values(["date", "realtime_start"]).to_string(index=False))

print("\n== longest and shortest release lags ==")
print(cpi.nlargest(5, "lag_days")[["release_date", "ref_month", "lag_days"]].to_string(index=False))
print(cpi.nsmallest(3, "lag_days")[["release_date", "ref_month", "lag_days"]].to_string(index=False))

mkt = pd.read_parquet(config.RAW_DIR / "market_prices.parquet").set_index("date")
print("\n== date of each asset's maximum ==")
print(mkt.idxmax().to_string())
