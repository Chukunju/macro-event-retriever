import sys
from src import config
from src.retrieval.embedder import SentenceEmbedder
from src.retrieval.index import get_collection
from src.retrieval.retriever import retrieve

query = " ".join(sys.argv[1:]) or "How did markets react the last time CPI came in hot while the Fed was hiking?"
res = retrieve(query, get_collection(config.CHROMA_DIR), SentenceEmbedder(), k=5)

p = res.parsed
active = {k: v for k, v in vars(p).items() if k != "text" and v not in (None, False)}
print(f"Query: {query}")
print(f"Parsed: {active}")
print(f"Events matching ALL criteria: {res.exact_matches}", end="")
print(f" | relaxed: {res.relaxed}" if res.relaxed else "")
for i, pr in enumerate(res.precedents, 1):
    score = f"score={pr.score}" if pr.score is not None else "sorted by date"
    print(f"\n#{i} ({score})")
    print(pr.context_text)
