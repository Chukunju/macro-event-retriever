import pandas as pd
from src import config
from src.features.events import build_event_table

config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

cpi = pd.read_parquet(config.RAW_DIR / "cpi_releases.parquet")
fed = pd.read_parquet(config.RAW_DIR / "fed_target.parquet")
mkt = pd.read_parquet(config.RAW_DIR / "market_prices.parquet")

ev = build_event_table(cpi, fed, mkt)
ev.to_parquet(config.PROCESSED_DIR / "events.parquet", index=False)
ev.to_csv(config.PROCESSED_DIR / "events.csv", index=False)

print(f"{len(ev)} events saved to data/processed/events.parquet (and events.csv)")
print(ev["event_type"].value_counts().to_string())
print("\nCPI surprise labels:")
print(ev.loc[ev.event_type == "CPI", "surprise_label"].value_counts(dropna=False).to_string())
print("\nLast 3 CPI events:")
cols = ["event_id", "cpi_mom_pct", "surprise_pp", "surprise_label", "SPY_d0_pct", "US10Y_d0_bp"]
print(ev[ev.event_type == "CPI"][cols].tail(3).round(2).to_string(index=False))
