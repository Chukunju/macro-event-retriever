import pathlib

p = pathlib.Path("eval/cases.py")
t = p.read_text(encoding="utf-8")
if "unexpectedly high CPI reading" in t.split("# Held-out parser cases")[0]:
    raise SystemExit("already patched")

moved = """    ("Stocks after an unexpectedly high CPI reading", dict(event_type="CPI", surprise_label="hot")),
    ("CPI beat expectations in a rate-hiking cycle",
     dict(event_type="CPI", surprise_label="hot", fed_regime="hiking")),
    ("How did markets react when inflation cooled and the Fed was cutting rates?",
     dict(event_type="CPI", surprise_label="cold", fed_regime="cutting")),
"""
marker = "]\n\n# Retrieval cases"
if t.count(marker) != 1:
    raise SystemExit("marker not found - paste me eval/cases.py")
t = t.replace(marker, moved + marker)

head = t.split("# Held-out parser cases")[0]
fresh = """# Held-out parser cases: written separately and NOT used to tune the parser. Report them separately.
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
"""
p.write_text(head + fresh, encoding="utf-8")
print("cases patched")
