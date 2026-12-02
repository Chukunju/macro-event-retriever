import sys
from src import config
from src.generation.context import retrieval_notes
from src.generation.validated import answer_with_validation
from src.retrieval.embedder import SentenceEmbedder
from src.retrieval.index import get_collection
from src.retrieval.retriever import retrieve

query = " ".join(sys.argv[1:]) or "How did markets react the last time CPI came in hot while the Fed was hiking?"

res = retrieve(query, get_collection(config.CHROMA_DIR), SentenceEmbedder(), k=5)
print("Interpreted as:", retrieval_notes(res)[0].replace("Question interpreted as: ", ""), flush=True)
ans = answer_with_validation(query, res)
v = ans["validation"]

print(f"Question: {query}\n")
print("Answer:" if v["ok"] else "Answer (NOT VERIFIED - see problems below):")
print(ans["summary"])
if ans.get("limitations"):
    print("\nLimitations:")
    print(ans["limitations"])

print("\nRetrieved:", ", ".join(ans["retrieved_events"]))
print("Cited:    ", ", ".join(ans["cited_events"]) or "(none)")

print()
if v["ok"]:
    print(f"VALIDATED: every cited event was retrieved and every number appears in the source records ({v['attempts']} attempt(s)).")
else:
    print(f"NOT VERIFIED after {v['attempts']} attempt(s). Problems:")
    for e in v["errors"]:
        print(" -", e)
if v["ok"] and v.get("first_attempt_errors"):
    print("(the first attempt failed and was repaired; its problems were:)")
    for e in v["first_attempt_errors"]:
        print("  -", e)
for w in v["warnings"]:
    print(" (note)", w)
