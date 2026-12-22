"""Summarise traces/spans.jsonl: per-span latency and the verified rate of the traced turns.
python scripts/summarize_traces.py [path]"""
import json
import statistics as st
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "traces/spans.jsonl"
by, roots = defaultdict(list), []
for line in open(path, encoding="utf-8"):
    r = json.loads(line)
    by[r["name"]].append(r["duration_ms"])
    if r["name"] == "agent.ask":
        roots.append(r["attributes"])
n = len(roots)
print(f"{n} traced turns, {sum(bool(a.get('verified')) for a in roots)} verified, "
      f"{sum(a.get('attempts', 1) > 1 for a in roots)} needed a retry")
print("\n| span | count | median ms | max ms |\n|---|---|---|---|")
for name in sorted(by):
    v = by[name]
    print(f"| {name} | {len(v)} | {st.median(v):.0f} | {max(v):.0f} |")