import json
import pandas as pd
from src import config
from src.features.documents import build_documents

ev = pd.read_parquet(config.PROCESSED_DIR / "events.parquet")
docs = build_documents(ev)

out = config.PROCESSED_DIR / "documents.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for d in docs:
        f.write(json.dumps(d) + "\n")

print(f"{len(docs)} documents written to {out}")
by_id = {d["event_id"]: d for d in docs}
for eid in ["CPI-2022-07-13", "FOMC-2022-03-16", "CPI-2000-01-14"]:
    if eid in by_id:
        print("\n--- context_text (what the LLM will see) ---")
        print(by_id[eid]["context_text"])
        print("--- retrieval_text (what gets embedded) ---")
        print(by_id[eid]["retrieval_text"])
