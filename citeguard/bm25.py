"""BM25 (Okapi) lexical index."""
from __future__ import annotations
import math
from collections import Counter
from .text import tokenize

class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(t) for t in texts]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.n = len(texts)
        self.avg_len = (sum(self.doc_len) / self.n) if self.n else 0.0
        self.tf = [Counter(t) for t in self.doc_tokens]
        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        # Robertson IDF with +1 smoothing so scores stay non-negative.
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score(self, query: str, doc_idx: int) -> float:
        if self.n == 0 or self.avg_len == 0:
            return 0.0
        total = 0.0
        dl = self.doc_len[doc_idx]
        for term in tokenize(query):
            tf = self.tf[doc_idx].get(term, 0)
            if not tf:
                continue
            idf = self.idf.get(term, 0.0)
            denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
            total += idf * (tf * (self.k1 + 1)) / denom
        return total

    def scores(self, query: str) -> list[float]:
        return [self.score(query, i) for i in range(self.n)]
