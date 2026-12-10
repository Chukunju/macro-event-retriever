from collections import defaultdict

import numpy as np

from src.retrieval.bm25 import BM25


def reciprocal_rank_fusion(rankings: list, k: int = 60) -> list:
    """rankings: lists of document indices, best first. Returns [(index, fused_score)], best first."""
    score = defaultdict(float)
    for ranking in rankings:
        for pos, i in enumerate(ranking, start=1):
            score[i] += 1.0 / (k + pos)
    return sorted(score.items(), key=lambda x: (-x[1], x[0]))


def _order(scores) -> list:
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


class HybridIndex:
    """Dense (exact cosine) + BM25 retrieval over every event, fused with reciprocal rank fusion."""

    def __init__(self, ids, texts, metas, embeddings):
        self.ids, self.texts, self.metas = list(ids), list(texts), list(metas)
        self.E = np.asarray(embeddings, dtype=np.float32)
        self.bm25 = BM25(self.texts)

    @classmethod
    def from_collection(cls, col):
        got = col.get(include=["documents", "metadatas", "embeddings"])
        return cls(got["ids"], got["documents"], got["metadatas"], got["embeddings"])

    def rank(self, query: str, emb, mode: str = "hybrid", reranker=None, pool: int = 30, rrf_k: int = 60) -> list:
        """Full ordering of all documents (indices), best first."""
        dense = self.E @ np.asarray(emb.encode([query])[0], dtype=np.float32)
        dense_order = _order(dense)
        if mode == "dense":
            return dense_order
        bm = self.bm25.scores(query)
        bm_order = [i for i in _order(bm) if bm[i] > 0]
        if mode == "bm25":
            return bm_order + [i for i in range(len(bm)) if bm[i] <= 0]
        fused = [i for i, _ in reciprocal_rank_fusion([dense_order, bm_order], k=rrf_k)]
        if reranker is None:
            return fused
        head, tail = fused[:pool], fused[pool:]
        scores = reranker.score(query, [self.texts[i] for i in head])
        reordered = [i for _, i in sorted(zip(scores, head), key=lambda x: (-x[0], x[1]))]
        return reordered + tail
