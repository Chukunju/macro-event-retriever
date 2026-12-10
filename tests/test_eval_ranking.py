from eval.cases import RANKING_CASES
from run_eval_ranking import evaluate, report
from src.retrieval.embedder import HashEmbedder
from src.retrieval.hybrid import HybridIndex
from tests.test_api import col  # noqa: F401  (pytest fixture)


class AnyReranker:
    def score(self, query, texts):
        return [float(len(t)) for t in texts]


def test_ranking_harness_runs_end_to_end(col):
    index = HybridIndex.from_collection(col)
    rows, per_query, skipped, base = evaluate(index, HashEmbedder(), RANKING_CASES, AnyReranker())
    assert list(rows) == ["Dense (MiniLM)", "BM25", "Hybrid (RRF)", "Hybrid + cross-encoder"]
    assert per_query and all(0.0 <= m["ndcg10"] <= 1.0 for ms in rows.values() for m in ms)
    text = report(rows, per_query, skipped, base, len(index.ids))
    assert "| Hybrid (RRF) |" in text and "nDCG@10 per query" in text


def test_report_handles_a_corpus_with_no_relevant_events(col):
    index = HybridIndex.from_collection(col)
    cases = [dict(query="nothing matches", grade=lambda m: 0)]
    rows, per_query, skipped, base = evaluate(index, HashEmbedder(), cases)
    assert "No query has a fully relevant event" in report(rows, per_query, skipped, base, len(index.ids))


def test_paired_summary_matches_hand_values():
    from run_eval_ranking import paired_summary
    m, lo, hi, w, t, l, loo_min, loo_max = paired_summary([0, 0, 0, 0], [1, 1, 1, 1])
    assert (m, lo, hi, w, t, l, loo_min, loo_max) == (1.0, 1.0, 1.0, 4, 0, 0, 1.0, 1.0)
    m, lo, hi, w, t, l, loo_min, loo_max = paired_summary([0, 0, 0, 0], [0, 0, 0, 0.9])
    assert abs(m - 0.225) < 1e-9 and (w, t, l) == (1, 3, 0)
    assert loo_min == 0.0 and abs(loo_max - 0.3) < 1e-9 and lo >= 0.0


def test_report_includes_the_paired_comparison(col):
    index = HybridIndex.from_collection(col)
    rows, per_query, skipped, base = evaluate(index, HashEmbedder(), RANKING_CASES, AnyReranker())
    text = report(rows, per_query, skipped, base, len(index.ids))
    assert "Difference in nDCG@10 against dense" in text and "Leave-one-out range" in text
