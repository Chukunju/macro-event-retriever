import numpy as np
import pandas as pd

ASSETS = {
    "SPY": ("S&P 500 (SPY)", "pct"),
    "US10Y": ("10-year Treasury yield", "bp"),
    "DXY": ("US dollar index", "pct"),
    "GOLD": ("gold (GLD)", "pct"),
}

SURPRISE_WORDS = {
    "hot": "hotter than the recent trend",
    "cold": "cooler than the recent trend",
    "inline": "in line with the recent trend",
}
REGIME_WORDS = {
    "hiking": "in a rate-hiking cycle",
    "cutting": "in a rate-cutting cycle",
    "steady": "holding rates steady",
}


def _long_date(ts) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts:%B} {ts.day}, {ts.year}"


def _cpi_text(r) -> str:
    parts = [f"CPI inflation report for {pd.Timestamp(r['ref_month']):%B %Y}, "
             f"published {_long_date(r['event_date'])}."]
    if pd.notna(r.get("surprise_label")):
        parts.append(
            f"Inflation came in {SURPRISE_WORDS[r['surprise_label']]}: monthly CPI "
            f"{r['cpi_mom_pct']:+.2f}%, {r['surprise_pp']:+.2f} percentage points versus "
            f"the average of the previous six releases.")
    else:
        parts.append(f"Monthly CPI was {r['cpi_mom_pct']:+.2f}%.")
    if pd.notna(r.get("cpi_yoy_pct")):
        parts.append(f"Annual inflation was {r['cpi_yoy_pct']:.1f}%.")
    if pd.notna(r.get("fed_regime")):
        parts.append(f"The Fed was {REGIME_WORDS[r['fed_regime']]}, "
                     f"with its target rate at {r['fed_target']:.2f}%.")
    else:
        parts.append(f"The Fed's target rate was {r['fed_target']:.2f}%.")
    return " ".join(parts)


def _fomc_text(r) -> str:
    verb = "raised" if r["direction"] == "hike" else "cut"
    parts = [f"Federal Reserve (FOMC) interest rate {r['direction']} announced "
             f"{_long_date(r['event_date'])}: the Fed {verb} its target rate by "
             f"{abs(r['change_bp']):.0f} basis points to {r['fed_target']:.2f}%."]
    if pd.notna(r.get("latest_cpi_yoy_pct")):
        parts.append(f"Annual inflation was {r['latest_cpi_yoy_pct']:.1f}% at the time.")
    return " ".join(parts)


def _reaction_lines(r) -> list:
    lines = []
    for asset, (name, kind) in ASSETS.items():
        unit = "%" if kind == "pct" else " bp"
        digits = 2 if kind == "pct" else 1
        bits = []
        d0 = r.get(f"{asset}_d0_{kind}")
        if pd.notna(d0):
            z = r.get(f"{asset}_z")
            z_txt = f" (z={z:+.1f})" if pd.notna(z) else ""
            bits.append(f"day 0 {d0:+.{digits}f}{unit}{z_txt}")
        for k, label in ((5, "5 trading days"), (20, "20 trading days")):
            v = r.get(f"{asset}_d{k}_{kind}")
            if pd.notna(v):
                bits.append(f"{label} {v:+.{digits}f}{unit}")
        if bits:
            lines.append(f"- {name}: " + ", ".join(bits))
    return lines


def _metadata(r) -> dict:
    meta = {}
    for col, val in r.items():
        if not pd.notna(val):
            continue
        if isinstance(val, pd.Timestamp):
            meta[col] = val.strftime("%Y-%m-%d")
        elif isinstance(val, (np.integer, int)):
            meta[col] = int(val)
        elif isinstance(val, (np.floating, float)):
            meta[col] = round(float(val), 4)
        else:
            meta[col] = str(val)
    meta["year"] = int(pd.Timestamp(r["event_date"]).year)
    return meta


def build_documents(events: pd.DataFrame) -> list:
    docs = []
    for _, r in events.iterrows():
        retrieval_text = _cpi_text(r) if r["event_type"] == "CPI" else _fomc_text(r)
        lines = _reaction_lines(r)
        context_text = f"[{r['event_id']}] {retrieval_text}"
        if lines:
            context_text += ("\nMarket reaction (cumulative move from the prior close):\n"
                             + "\n".join(lines))
        docs.append({
            "event_id": r["event_id"],
            "retrieval_text": retrieval_text,
            "context_text": context_text,
            "metadata": _metadata(r),
        })
    return docs
