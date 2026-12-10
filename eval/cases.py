"""Hand-written evaluation cases. Edit freely: the more realistic the phrasing, the more useful the eval."""

# (query, expected parse). Any field not listed must stay at its default (None / False).
PARSER_CASES = [
    ("How did stocks react when CPI came in hot?", dict(event_type="CPI", surprise_label="hot")),
    ("What happened to markets after a cold CPI print?", dict(event_type="CPI", surprise_label="cold")),
    ("CPI surprised to the upside while the Fed was hiking",
     dict(event_type="CPI", surprise_label="hot", fed_regime="hiking")),
    ("Hotter than expected inflation report during a tightening cycle",
     dict(event_type="CPI", surprise_label="hot", fed_regime="hiking")),
    ("Softer than expected CPI while the Fed was easing",
     dict(event_type="CPI", surprise_label="cold", fed_regime="cutting")),
    ("CPI in line with expectations", dict(event_type="CPI", surprise_label="inline")),
    ("Fed cut rates by 50 basis points", dict(event_type="FOMC", direction="cut", target_bp=50.0)),
    ("What happened when the Fed raised rates by a quarter point?",
     dict(event_type="FOMC", direction="hike", target_bp=25.0)),
    ("FOMC hiked 75bp", dict(event_type="FOMC", direction="hike", target_bp=75.0)),
    ("Emergency rate cut", dict(event_type="FOMC", direction="cut")),
    ("How did the market react the last time the Fed hiked?",
     dict(event_type="FOMC", direction="hike", recent=True)),
    ("Latest hot CPI report", dict(event_type="CPI", surprise_label="hot", recent=True)),
    ("CPI with inflation around 9%", dict(event_type="CPI", target_yoy=9.0)),
    ("Fed cut rates when inflation was 3%", dict(event_type="FOMC", direction="cut", target_yoy=3.0)),
    ("S&P 500 reaction to a 25 basis point rate hike", dict(event_type="FOMC", direction="hike", target_bp=25.0)),
    ("What happens when the central bank cuts rates?", dict(event_type="FOMC", direction="cut")),
    ("Markets when inflation data came in cooler than expected and rates were being cut",
     dict(event_type="CPI", surprise_label="cold", fed_regime="cutting")),
    ("CPI hot, Fed on hold", dict(event_type="CPI", surprise_label="hot", fed_regime="steady")),
    ("CPI cold while rates were steady", dict(event_type="CPI", surprise_label="cold", fed_regime="steady")),
    ("Powell raised rates 75 bps", dict(event_type="FOMC", direction="hike", target_bp=75.0)),
    ("How did the dollar react to hot CPI?", dict(event_type="CPI", surprise_label="hot")),
    ("What happened after the Fed's biggest rate hike?", dict(event_type="FOMC", direction="hike")),
    ("CPI came in at 0.5% monthly", dict(event_type="CPI", target_mom=0.5)),
    ("Monthly CPI of 0.5%", dict(event_type="CPI", target_mom=0.5)),
    ("Inflation printed hot in a hiking cycle", dict(event_type="CPI", surprise_label="hot", fed_regime="hiking")),
    ("Rate cut cycle and cold inflation prints",
     dict(event_type="CPI", surprise_label="cold", fed_regime="cutting")),
    ("Stocks after an unexpectedly high CPI reading", dict(event_type="CPI", surprise_label="hot")),
    ("CPI beat expectations in a rate-hiking cycle",
     dict(event_type="CPI", surprise_label="hot", fed_regime="hiking")),
    ("How did markets react when inflation cooled and the Fed was cutting rates?",
     dict(event_type="CPI", surprise_label="cold", fed_regime="cutting")),
]

# Retrieval cases: `pred` says what a correct result looks like; `target` is an optional numeric preference.
FILTER_CASES = [
    dict(query="CPI came in hot while the Fed was hiking",
         pred=lambda m: m.get("event_type") == "CPI" and m.get("surprise_label") == "hot"
         and m.get("fed_regime") == "hiking"),
    dict(query="CPI came in cold while the Fed was cutting",
         pred=lambda m: m.get("event_type") == "CPI" and m.get("surprise_label") == "cold"
         and m.get("fed_regime") == "cutting"),
    dict(query="Fed cut rates by 50 basis points",
         pred=lambda m: m.get("event_type") == "FOMC" and m.get("direction") == "cut",
         target=(lambda m: abs(m["change_bp"]) if "change_bp" in m else None, 50.0, "size in bp")),
    dict(query="Fed hiked rates by 75 basis points",
         pred=lambda m: m.get("event_type") == "FOMC" and m.get("direction") == "hike",
         target=(lambda m: abs(m["change_bp"]) if "change_bp" in m else None, 75.0, "size in bp")),
    dict(query="CPI came in hot with inflation around 9%",
         pred=lambda m: m.get("event_type") == "CPI" and m.get("surprise_label") == "hot",
         target=(lambda m: m.get("cpi_yoy_pct"), 9.0, "annual inflation %")),
    dict(query="CPI came in cold with inflation around 2%",
         pred=lambda m: m.get("event_type") == "CPI" and m.get("surprise_label") == "cold",
         target=(lambda m: m.get("cpi_yoy_pct"), 2.0, "annual inflation %")),
    dict(query="Fed raised rates when inflation was above 5%",
         pred=lambda m: m.get("event_type") == "FOMC" and m.get("direction") == "hike",
         target=(lambda m: m.get("latest_cpi_yoy_pct"), 5.0, "annual inflation %")),
]

# Queries the rule-based parser cannot read, so only embeddings can help. Compared against the base rate.
SEMANTIC_CASES = [
    dict(query="periods of runaway inflation while the central bank was tightening",
         pred=lambda m: m.get("event_type") == "CPI" and (m.get("cpi_yoy_pct") or 0) >= 5
         and m.get("fed_regime") == "hiking"),
    dict(query="deflation scare with very low inflation",
         pred=lambda m: m.get("event_type") == "CPI" and m.get("cpi_yoy_pct") is not None
         and m["cpi_yoy_pct"] <= 1.0),
    dict(query="emergency easing during a crisis",
         pred=lambda m: m.get("event_type") == "FOMC" and m.get("direction") == "cut"
         and abs(m.get("change_bp", 0)) >= 50),
    dict(query="aggressive large tightening moves",
         pred=lambda m: m.get("event_type") == "FOMC" and m.get("direction") == "hike"
         and abs(m.get("change_bp", 0)) >= 50),
    dict(query="inflation cooling as the central bank lowers rates",
         pred=lambda m: m.get("event_type") == "CPI" and m.get("surprise_label") == "cold"
         and m.get("fed_regime") == "cutting"),
]

# Held-out parser cases: written separately and NOT used to tune the parser. Report them separately.
PARSER_HOLDOUT = [
    ("What happened to equities when the Fed announced a 25 bp cut?",
     dict(event_type="FOMC", direction="cut", target_bp=25.0)),
    ("Stocks after a CPI report that beat forecasts", dict(event_type="CPI", surprise_label="hot")),
    ("Weak CPI print while the Fed was in an easing cycle",
     dict(event_type="CPI", surprise_label="cold", fed_regime="cutting")),
    ("Last time CPI was above 6%", dict(event_type="CPI", target_yoy=6.0, recent=True)),
    ("Fed raised rates by 100 basis points", dict(event_type="FOMC", direction="hike", target_bp=100.0)),
    ("Hot CPI and the Fed was raising rates", dict(event_type="CPI", surprise_label="hot", fed_regime="hiking")),
    ("Cold CPI report, rates on pause", dict(event_type="CPI", surprise_label="cold", fed_regime="steady")),
    ("What was the market reaction to the Fed's emergency rate cuts?", dict(event_type="FOMC", direction="cut")),
    ("Inflation at 2% and CPI in line with expectations",
     dict(event_type="CPI", surprise_label="inline", target_yoy=2.0)),
    ("CPI up 0.4% month over month", dict(event_type="CPI", target_mom=0.4)),
]

# Phase 7b: free-form questions for the end-to-end faithfulness run.
FAITHFULNESS_QUESTIONS = [
    "How did markets react the last time CPI came in hot while the Fed was hiking?",
    "How did markets react when CPI came in cold while the Fed was cutting?",
    "What happened when the Fed hiked rates by 75 basis points?",
    "What happened when the Fed cut rates by 50 basis points?",
    "How did markets react when CPI came in hot with inflation around 9%?",
    "Latest hot CPI report",
    "What happened after the Fed raised rates by a quarter point?",
    "How did the S&P 500 react to cold CPI prints?",
    "Fed cut rates when inflation was 3%",
    "How did markets react when CPI came in in line while the Fed was on hold?",
    "The most recent time the Fed cut rates",
    "CPI came in hot with the Fed cutting rates",
]

# Phase 7b: specific events used to test what an ungrounded model remembers (ground truth = our dataset).
FACT_EVENTS = [
    "CPI-2022-07-13", "CPI-2022-06-10", "FOMC-2022-03-16", "FOMC-2022-09-21", "FOMC-2024-09-18",
    "FOMC-2008-01-30", "FOMC-2001-01-03", "CPI-2001-09-18", "CPI-2003-01-16", "CPI-2019-10-10",
    "CPI-2023-10-12", "CPI-2026-10-14",
]

# Milestone 1: graded relevance for ranking metrics. grade: 2 = fully relevant, 1 = partly relevant, 0 = not relevant.
def _is(m, t):
    return m.get("event_type") == t


RANKING_CASES = [
    dict(query="emergency rate cuts in a crisis",
         grade=lambda m: 2 if _is(m, "FOMC") and m.get("direction") == "cut" and abs(m.get("change_bp", 0)) >= 50
         else 1 if _is(m, "FOMC") and m.get("direction") == "cut" else 0),
    dict(query="aggressive large tightening moves",
         grade=lambda m: 2 if _is(m, "FOMC") and m.get("direction") == "hike" and abs(m.get("change_bp", 0)) >= 50
         else 1 if _is(m, "FOMC") and m.get("direction") == "hike" else 0),
    dict(query="small quarter point rate increases",
         grade=lambda m: 2 if _is(m, "FOMC") and m.get("direction") == "hike" and abs(m.get("change_bp", 0)) == 25
         else 1 if _is(m, "FOMC") and m.get("direction") == "hike" else 0),
    dict(query="the Fed raised rates while inflation was very high",
         grade=lambda m: 2 if _is(m, "FOMC") and m.get("direction") == "hike"
         and (m.get("latest_cpi_yoy_pct") or 0) >= 5
         else 1 if _is(m, "FOMC") and m.get("direction") == "hike" else 0),
    dict(query="the Fed cut rates while inflation was low",
         grade=lambda m: 2 if _is(m, "FOMC") and m.get("direction") == "cut"
         and m.get("latest_cpi_yoy_pct") is not None and m["latest_cpi_yoy_pct"] <= 2.5
         else 1 if _is(m, "FOMC") and m.get("direction") == "cut" else 0),
    dict(query="periods of runaway inflation while the central bank was tightening",
         grade=lambda m: 2 if _is(m, "CPI") and (m.get("cpi_yoy_pct") or 0) >= 5 and m.get("fed_regime") == "hiking"
         else 1 if _is(m, "CPI") and ((m.get("cpi_yoy_pct") or 0) >= 5 or m.get("fed_regime") == "hiking") else 0),
    dict(query="deflation scare with very low inflation",
         grade=lambda m: 2 if _is(m, "CPI") and m.get("cpi_yoy_pct") is not None and m["cpi_yoy_pct"] <= 1.0
         else 1 if _is(m, "CPI") and m.get("cpi_yoy_pct") is not None and m["cpi_yoy_pct"] <= 2.0 else 0),
    dict(query="inflation cooling as the central bank lowers rates",
         grade=lambda m: 2 if _is(m, "CPI") and m.get("surprise_label") == "cold" and m.get("fed_regime") == "cutting"
         else 1 if _is(m, "CPI") and (m.get("surprise_label") == "cold" or m.get("fed_regime") == "cutting") else 0),
    dict(query="inflation reports that surprised to the upside while rates were rising",
         grade=lambda m: 2 if _is(m, "CPI") and m.get("surprise_label") == "hot" and m.get("fed_regime") == "hiking"
         else 1 if _is(m, "CPI") and (m.get("surprise_label") == "hot" or m.get("fed_regime") == "hiking") else 0),
    dict(query="soft inflation data when the Fed was standing still",
         grade=lambda m: 2 if _is(m, "CPI") and m.get("surprise_label") == "cold" and m.get("fed_regime") == "steady"
         else 1 if _is(m, "CPI") and (m.get("surprise_label") == "cold" or m.get("fed_regime") == "steady") else 0),
    dict(query="high inflation while the Fed held rates steady",
         grade=lambda m: 2 if _is(m, "CPI") and (m.get("cpi_yoy_pct") or 0) >= 4 and m.get("fed_regime") == "steady"
         else 1 if _is(m, "CPI") and (m.get("cpi_yoy_pct") or 0) >= 4 else 0),
    dict(query="inflation roughly in line with the recent trend",
         grade=lambda m: 2 if _is(m, "CPI") and m.get("surprise_label") == "inline" else 0),
]
