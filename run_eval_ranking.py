import sys

import numpy as np

from eval.cases import RANKING_CASES as _BASE_CASES
from eval.cases_extra import EXTRA_CASES
RANKING_CASES = _BASE_CASES + EXTRA_CASES
from eval.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from src import config
from src.retrieval.hybrid import HybridIndex

REPORT = config.ROOT / "eval" / "results_ranking.md"


def evaluate(index, emb, cases, reranker=None):
    systems = {"Dense (MiniLM)": ("dense", None), "BM25": ("bm25", None), "Hybrid (RRF)": ("hybrid", None)}
    if reranker is not None:
        systems["Hybrid + cross-encoder"] = ("hybrid", reranker)
    rows = {name: [] for name in systems}
    per_query, skipped, base_rates = [], [], []
    for c in cases:
        grades = [c["grade"](m) for m in index.metas]
        total = sum(g >= 2 for g in grades)
        if total == 0:
            skipped.append(c["query"])
            continue
        base_rates.append(total / len(grades))
        line = {"query": c["query"], "relevant": total}
        for name, (mode, rr) in systems.items():
            order = index.rank(c["query"], emb, mode=mode, reranker=rr)
            ranked = [grades[i] for i in order]
            m = {"p5": precision_at_k(ranked, 5), "r20": recall_at_k(ranked, total, 20),
                 "mrr": reciprocal_rank(ranked), "ndcg10": ndcg_at_k(ranked, grades, 10)}
            rows[name].append(m)
            line[name] = m["ndcg10"]
        per_query.append(line)
    return rows, per_query, skipped, float(np.mean(base_rates)) if base_rates else float("nan")


def paired_summary(base, other, seed=0, n_boot=2000):
    """Mean per-query difference (other - base) with a 95% bootstrap interval and a leave-one-out range."""
    d = np.array(other, dtype=float) - np.array(base, dtype=float)
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    loo = [np.delete(d, i).mean() for i in range(len(d))] if len(d) > 1 else [d.mean()]
    wins, losses = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    return float(d.mean()), float(lo), float(hi), wins, len(d) - wins - losses, losses, float(min(loo)), float(max(loo))


def report(rows, per_query, skipped, base_rate, n_docs) -> str:
    if not per_query:
        return "# Ranking evaluation\n\nNo query has a fully relevant event in the data.\n"
    out = ["# Ranking evaluation\n",
           f"{len(per_query)} queries over {n_docs} events, graded relevance (2 = fully relevant, 1 = partly). "
           "Precision, recall and MRR count only fully relevant events. These are free-text queries with no filters, "
           "so this tests the retrieval component on its own.\n",
           f"Random ordering would give precision@5 of about {base_rate:.2f}.\n",
           "| System | Precision@5 | Recall@20 | MRR | nDCG@10 |", "|---|---|---|---|---|"]
    for name, ms in rows.items():
        mean = lambda key: float(np.mean([m[key] for m in ms]))
        out.append(f"| {name} | {mean('p5'):.2f} | {mean('r20'):.2f} | {mean('mrr'):.2f} | {mean('ndcg10'):.2f} |")
    base_name = "Dense (MiniLM)"
    if base_name in rows and len(rows) > 1 and len(per_query) > 1:
        out += ["", "Difference in nDCG@10 against dense (paired over queries; 95% bootstrap interval; the last "
                "column is the mean when each single query is left out in turn):\n",
                "| System | Mean difference | 95% interval | Wins / ties / losses | Leave-one-out range |",
                "|---|---|---|---|---|"]
        for name in rows:
            if name == base_name:
                continue
            m, lo, hi, w, ti, lo_n, l_min, l_max = paired_summary(
                [x["ndcg10"] for x in rows[base_name]], [x["ndcg10"] for x in rows[name]])
            out.append(f"| {name} | {m:+.2f} | {lo:+.2f} to {hi:+.2f} | {w} / {ti} / {lo_n} | "
                       f"{l_min:+.2f} to {l_max:+.2f} |")
    names = list(rows)
    out += ["", "nDCG@10 per query:\n", "| Query | Relevant events | " + " | ".join(names) + " |",
            "|---|---|" + "---|" * len(names)]
    for q in per_query:
        out.append(f"| {q['query']} | {q['relevant']} | " + " | ".join(f"{q[n]:.2f}" for n in names) + " |")
    if skipped:
        out += ["", "Skipped (no fully relevant event exists in the data): " + "; ".join(skipped)]
    out.append("")
    return "\n".join(out)


def main(col, emb, reranker=None):
    index = HybridIndex.from_collection(col)
    text = report(*evaluate(index, emb, RANKING_CASES, reranker), len(index.ids))
    print(text)
    REPORT.write_text(text, encoding="utf-8")
    print("Saved to eval/results_ranking.md")


if __name__ == "__main__":
    from src.retrieval.embedder import SentenceEmbedder
    from src.retrieval.index import get_collection
    reranker = None
    if "--rerank" in sys.argv:
        from src.retrieval.rerank import CrossEncoderReranker
        reranker = CrossEncoderReranker()
    main(get_collection(config.CHROMA_DIR), SentenceEmbedder(), reranker)
