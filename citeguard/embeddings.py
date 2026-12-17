"""Deterministic hashing-vector embeddings.

Each content token (plus adjacent bigrams) is hashed into a fixed-size
vector with a signed increment, then L2-normalised. This is NOT a semantic
model — it captures lexical overlap in vector form, which is exactly why
CiteGuard fuses it with BM25 and verifies citations afterwards. Swap in a
real embedder via the Embedder protocol for semantic recall.
"""
from __future__ import annotations
import hashlib, math
from typing import Sequence
from .text import tokenize

def _hash(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "little")

class HashingEmbedder:
    def __init__(self, dim: int = 256):
        if dim < 16:
            raise ValueError("dim must be >= 16")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = tokenize(text)
        features = list(toks) + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
        for f in features:
            h = _hash(f)
            vec[h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]

def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vector dimension mismatch")
    # Inputs from HashingEmbedder are normalised, but normalise defensively
    # so pluggable embedders that return raw vectors still work.
    na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)
