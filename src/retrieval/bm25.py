import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list:
    return TOKEN_RE.findall(text.lower())


class BM25:
    """Okapi BM25 over a small in-memory corpus."""

    def __init__(self, docs: list, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        tokens = [tokenize(d) for d in docs]
        self.n = len(docs)
        self.lengths = [len(t) for t in tokens]
        self.avgdl = sum(self.lengths) / max(self.n, 1)
        self.tf = [Counter(t) for t in tokens]
        df = Counter()
        for t in tokens:
            df.update(set(t))
        self.idf = {w: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: str) -> list:
        terms = set(tokenize(query))
        out = []
        for tf, dl in zip(self.tf, self.lengths):
            s = 0.0
            for w in terms:
                f = tf.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out
