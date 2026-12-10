from src.retrieval.bm25 import BM25, tokenize
from src.retrieval.embedder import HashEmbedder
from src.retrieval.hybrid import HybridIndex, reciprocal_rank_fusion
from tests.test_api import col  # noqa: F401  (pytest fixture)


def test_tokenizer_lowercases_and_splits_numbers():
    assert tokenize("CPI rose +0.65%!") == ["cpi", "rose", "0", "65"]


def test_bm25_prefers_repeated_and_rare_terms():
    docs = ["the cat sat", "the dog barked", "cat cat cat food"]
    s = BM25(docs).scores("cat")
    assert s[2] > s[0] > 0 and s[1] == 0.0
    rare = BM25(["a b", "a c", "a d", "x"]).scores("a x")
    assert rare[3] > max(rare[:3])


def test_rrf_rewards_agreement_between_rankings():
    fused = [i for i, _ in reciprocal_rank_fusion([[0, 1], [2, 1]])]
    assert fused[0] == 1
    assert sorted(fused) == [0, 1, 2]


def _index():
    texts = ["CPI hot inflation hiking cycle", "Fed cut rates emergency crisis", "Fed raised rates by 75 basis points",
             "special quiet report", "CPI cold inflation cutting cycle", "Fed hiked rates quarter point"]
    emb = HashEmbedder()
    return HybridIndex([f"E{i}" for i in range(6)], texts, [{} for _ in texts], emb.encode(texts)), emb


class WantsSpecial:
    def score(self, query, texts):
        return [1.0 if "special" in t else 0.0 for t in texts]


def test_every_mode_returns_a_full_ordering():
    index, emb = _index()
    for mode in ("dense", "bm25", "hybrid"):
        assert sorted(index.rank("Fed rates crisis", emb, mode=mode)) == list(range(6))
    assert index.rank("Fed rates crisis", emb, mode="bm25")[0] == 1


def test_reranker_reorders_the_candidate_pool():
    index, emb = _index()
    plain = index.rank("Fed rates crisis", emb, mode="hybrid")
    reranked = index.rank("Fed rates crisis", emb, mode="hybrid", reranker=WantsSpecial())
    assert plain[0] != 3 and reranked[0] == 3
    assert sorted(reranked) == list(range(6))


def test_index_builds_from_a_chroma_collection(col):
    index = HybridIndex.from_collection(col)
    assert len(index.ids) == 8 and index.E.shape[0] == 8
    order = index.rank("CPI came in hot while the Fed was hiking", HashEmbedder())
    assert sorted(order) == list(range(8))
