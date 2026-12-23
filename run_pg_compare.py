"""Do Postgres + pgvector and Chroma return the same dense neighbours? Uses the 53 ranking-case queries."""
import numpy as np

from eval.cases import RANKING_CASES
from eval.cases_extra import EXTRA_CASES
from src import config
from src.retrieval import pg_store
from src.retrieval.embedder import SentenceEmbedder
from src.retrieval.hybrid import HybridIndex
from src.retrieval.index import get_collection

emb = SentenceEmbedder()
index = HybridIndex.from_collection(get_collection(config.CHROMA_DIR))
conn = pg_store.connect()


def ids_of(order):
    out = []
    for x in order:
        if isinstance(x, (tuple, list)):
            x = x[0]
        if isinstance(x, (int, np.integer)):
            x = index.ids[int(x)]
        out.append(x)
    return out


queries = [c["query"] for c in RANKING_CASES + EXTRA_CASES]
overlap, top1 = [], []
for q in queries:
    a = ids_of(index.rank(q, emb, mode="dense"))[:10]
    b = [i for i, _ in pg_store.search_dense(conn, np.asarray(emb.encode([q])[0], dtype=np.float32), k=10)]
    overlap.append(len(set(a) & set(b)) / 10)
    top1.append(a[0] == b[0])
n = len(queries)
print(f"{n} queries over {pg_store.count(conn)} events")
print(f"mean top-10 overlap with Chroma: {sum(overlap) / n:.3f}")
print(f"identical top-1: {sum(top1)} of {n}; identical top-10 sets: {sum(o == 1.0 for o in overlap)} of {n}")