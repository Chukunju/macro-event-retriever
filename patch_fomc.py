import pathlib

p = pathlib.Path("src/features/events.py")
t = p.read_text(encoding="utf-8")

if "RANGE_ERA_START" in t:
    print("already patched")
    raise SystemExit

edits = [
    ('SURPRISE_BAND = 0.10\n',
     'SURPRISE_BAND = 0.10\nRANGE_ERA_START = pd.Timestamp("2008-12-16")\n'),
    ('    ev = pd.DataFrame({\n        "event_id": "FOMC-" + ch["date"].dt.strftime("%Y-%m-%d"),\n        "event_type": "FOMC",\n        "event_date": ch["date"].to_numpy(),\n',
     '    announce = ch["date"].where(ch["date"] <= RANGE_ERA_START, ch["date"] - pd.Timedelta(days=1))\n\n    ev = pd.DataFrame({\n        "event_id": "FOMC-" + announce.dt.strftime("%Y-%m-%d"),\n        "event_type": "FOMC",\n        "event_date": announce.to_numpy(),\n        "effective_date": ch["date"].to_numpy(),\n'),
]
for old, new in edits:
    if t.count(old) != 1:
        print("NOT FOUND:", old[:60].replace("\n", " "))
        raise SystemExit("paste me build_fomc_events from your events.py")
    t = t.replace(old, new)

p.write_text(t, encoding="utf-8")
print("patched")
