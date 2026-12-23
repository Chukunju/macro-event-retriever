from types import SimpleNamespace as NS

import numpy as np

from src.generation.tools import EventTools
from src.retrieval import retriever

ROWS = [("A", [1.0, 0.0]), ("B", [0.8, 0.6]), ("C", [0.0, 1.0])]
DATES = {"A": "2020-01-01", "B": "2021-01-01", "C": "2022-01-01"}


class FakeCollection:
    def get(self, where=None, include=None):
        include = include or []
        out = {"ids": [i for i, _ in ROWS]}
        if "metadatas" in include:
            out["metadatas"] = [{"event_type": "FOMC", "context_text": f"text {i}", "event_date": DATES[i]} for i, _ in ROWS]
        if "embeddings" in include:
            out["embeddings"] = [v for _, v in ROWS]
        return out


class FakeEmbedder:
    def encode(self, texts):
        return [np.array([1.0, 0.0])]


class FakeReranker:
    scores = {"text A": 0.1, "text B": 0.5, "text C": 0.9}

    def __init__(self):
        self.calls = []

    def score(self, query, texts):
        self.calls.append(list(texts))
        return [self.scores[t] for t in texts]


def parsed(**kw):
    d = dict(event_type=None, surprise_label=None, fed_regime=None, direction=None,
             target_yoy=None, target_mom=None, target_bp=None, recent=False)
    d.update(kw)
    return NS(**d)


def run(monkeypatch, k=3, reranker=None, pool=30, **kw):
    monkeypatch.setattr(retriever, "parse_query", lambda q: parsed(**kw))
    res = retriever.retrieve("q", FakeCollection(), FakeEmbedder(), k=k, reranker=reranker, pool=pool)
    return [p.event_id for p in res.precedents], res


def test_default_order_is_unchanged(monkeypatch):
    assert run(monkeypatch)[0] == ["A", "B", "C"]


def test_reranker_reorders_the_candidates(monkeypatch):
    rr = FakeReranker()
    ids, _ = run(monkeypatch, reranker=rr)
    assert ids == ["C", "B", "A"] and rr.calls == [["text A", "text B", "text C"]]


def test_pool_limits_what_is_reranked(monkeypatch):
    rr = FakeReranker()
    ids, _ = run(monkeypatch, k=1, reranker=rr, pool=2)
    assert ids == ["B"] and rr.calls == [["text A", "text B"]]


def test_numeric_targets_keep_the_numeric_ordering(monkeypatch):
    rr = FakeReranker()
    ids, _ = run(monkeypatch, reranker=rr, target_bp=50.0)
    assert ids == ["A", "B", "C"] and rr.calls == []


def test_latest_queries_are_not_reranked(monkeypatch):
    rr = FakeReranker()
    ids, _ = run(monkeypatch, reranker=rr, recent=True)
    assert ids == ["C", "B", "A"] and rr.calls == []


def test_reranking_does_not_change_the_matching_set(monkeypatch):
    _, a = run(monkeypatch)
    _, b = run(monkeypatch, reranker=FakeReranker())
    assert a.exact_matches == b.exact_matches == 3 and len(a.all_matches) == len(b.all_matches) == 3


def _result():
    p = NS(event_type="FOMC", surprise_label=None, fed_regime=None, direction="hike",
           target_bp=None, target_yoy=None, target_mom=None, recent=False)
    return NS(precedents=[NS(event_id="E1", metadata={"SPY_d0_pct": 1.0}, context_text="[E1] r")],
              exact_matches=3, relaxed=False, parsed=p, all_matches=[{"SPY_d0_pct": 1.0}])


def test_tools_pass_the_reranker_only_when_one_is_set(monkeypatch):
    monkeypatch.delenv("AGENT_RERANK", raising=False)
    seen = []

    def fn(query, col, emb, k=5, **kw):
        seen.append(kw)
        return _result()

    rr = object()
    EventTools(retrieve_fn=fn, reranker=rr).call("search_events", {"query": "Fed hike"})
    EventTools(retrieve_fn=fn).call("search_events", {"query": "Fed hike"})
    assert seen[0] == {"reranker": rr} and seen[1] == {}


def test_old_style_retrieve_functions_still_work(monkeypatch):
    monkeypatch.delenv("AGENT_RERANK", raising=False)

    def fn(query, col, emb, k=5):
        return _result()

    assert "error" not in EventTools(retrieve_fn=fn).call("search_events", {"query": "Fed hike"})