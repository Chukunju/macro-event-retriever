"""Does the cross-encoder help the LIVE retriever? Runs src.retrieval.retriever.retrieve with and without the
reranker (same parser filters, same pool) on the ranking cases and compares nDCG@10 of the 10 returned events.
Relevance comes from the metadata grading rules. python run_eval_rerank_live.py"""
import math
import random
from statistics import mean

from eval.cases import RANKING_CASES
from eval.cases_extra import EXTRA_CASES
from src import config
from src.retrieval.embedder import SentenceEmbedder
from src.retrieval.index import get_collection
from src.retrieval.rerank import CrossEncoderReranker
from src.retrieval.retriever import retrieve

col, emb, rr = get_collection(config.CHROMA_DIR), SentenceEmbedder(), CrossEncoderReranker()
got = col.get(include=["metadatas"])
metas = dict(zip(got["ids"], got["metadatas"]))


def ndcg(ranked, grades, k=10):
    dcg = sum((2 ** grades.get(i, 0) - 1) / math.log2(r + 2) for r, i in enumerate(ranked[:k]))
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(r + 2) for r, g in enumerate(ideal))
    return dcg / idcg if idcg else None


def boot(d, n=2000, seed=0):
    rng = random.Random(seed)
    m = sorted(mean(rng.choices(d, k=len(d))) for _ in range(n))
    return m[int(n * 0.025)], m[int(n * 0.975) - 1]


rows, short = [], 0
for c in RANKING_CASES + EXTRA_CASES:
    grades = {i: c["grade"](m) for i, m in metas.items()}
    base = [p.event_id for p in retrieve(c["query"], col, emb, k=10).precedents]
    rer = [p.event_id for p in retrieve(c["query"], col, emb, k=10, reranker=rr).precedents]
    a, b = ndcg(base, grades), ndcg(rer, grades)
    if a is None:
        continue
    short += len(base) < 10
    rows.append((c["query"], a, b, base != rer))

d = [b - a for _, a, b, _ in rows]
lo, hi = boot(d)
w, t, l = sum(x > 1e-9 for x in d), sum(abs(x) <= 1e-9 for x in d), sum(x < -1e-9 for x in d)
lines = ["# Live retriever: effect of the cross-encoder", "",
         f"{len(rows)} ranking queries. The live retriever applies the query parser's filters, then ranks by dense similarity (plus numeric "
         "closeness); with the reranker the top 30 of that ranking are reordered by the cross-encoder. Both runs return 10 events. "
         "Queries with numeric targets are not reranked. Relevance comes from the metadata grading rules.", "",
         "| Retriever | nDCG@10 |", "|---|---|",
         f"| Parser filters + dense | {mean(a for _, a, _, _ in rows):.3f} |",
         f"| + cross-encoder on the top 30 | {mean(b for _, _, b, _ in rows):.3f} |", "",
         f"Paired difference {mean(d):+.3f} (95% bootstrap interval {lo:+.3f} to {hi:+.3f}); wins / ties / losses {w} / {t} / {l}. "
         f"Order changed on {sum(r[3] for r in rows)} of {len(rows)} queries; {short} queries returned fewer than 10 events.", "",
         "| Query | Without | With | ", "|---|---|---|"]
lines += [f"| {q} | {a:.2f} | {b:.2f} |" for q, a, b, ch in rows if ch]
text = "\n".join(lines) + "\n"
open("eval/results_rerank_live.md", "w", encoding="utf-8").write(text)
print(text)