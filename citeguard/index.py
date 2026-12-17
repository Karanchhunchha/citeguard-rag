"""Hybrid index: BM25 + hashing vectors fused with Reciprocal Rank Fusion,
then reranked. Persistence is plain JSON (chunks + config; vectors and BM25
statistics are rebuilt deterministically on load)."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Iterable, Sequence
from .bm25 import BM25Index
from .chunking import chunk_documents
from .embeddings import HashingEmbedder, cosine
from .ingest import ingest_paths, ingest_strings
from .models import Chunk, Document, SearchResult
from .protocols import Embedder
from .rerank import rerank
from .text import tokenize

def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> dict[int, float]:
    """RRF: score(d) = sum over rankings of 1 / (k + rank(d)), rank 1-based."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_idx in enumerate(ranking, start=1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (k + rank)
    return fused

class CiteGuardIndex:
    def __init__(self, embedder: Embedder | None = None, *,
                 max_chars: int = 600, overlap_sentences: int = 1, rrf_k: int = 60):
        self.embedder: Embedder = embedder or HashingEmbedder()
        self.max_chars, self.overlap_sentences, self.rrf_k = max_chars, overlap_sentences, rrf_k
        self.chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []
        self._bm25: BM25Index | None = None

    # -- building ---------------------------------------------------------
    def _rebuild(self) -> None:
        self._vectors = self.embedder.embed_batch([c.text for c in self.chunks])
        self._bm25 = BM25Index([c.text for c in self.chunks])

    def add_documents(self, docs: Iterable[Document]) -> int:
        new = chunk_documents(list(docs), max_chars=self.max_chars,
                              overlap_sentences=self.overlap_sentences)
        self.chunks.extend(new)
        self._rebuild()
        return len(new)

    def add_strings(self, items: dict[str, str]) -> int:
        return self.add_documents(ingest_strings(items))

    def add_paths(self, paths: Iterable[str | Path]) -> int:
        return self.add_documents(ingest_paths(paths))

    @classmethod
    def from_paths(cls, paths, **kw) -> "CiteGuardIndex":
        idx = cls(**kw); idx.add_paths(paths); return idx

    @classmethod
    def from_strings(cls, items: dict[str, str], **kw) -> "CiteGuardIndex":
        idx = cls(**kw); idx.add_strings(items); return idx

    def __len__(self) -> int:
        return len(self.chunks)

    def chunk_by_id(self, chunk_id: str) -> Chunk | None:
        for c in self.chunks:
            if c.chunk_id == chunk_id:
                return c
        return None

    # -- search -----------------------------------------------------------
    def search(self, query: str, top_k: int = 5, *,
               candidate_pool: int = 20, source_boosts: dict[str, float] | None = None,
               use_rerank: bool = True) -> list[SearchResult]:
        if not self.chunks or not tokenize(query):
            return []
        assert self._bm25 is not None
        bm25 = self._bm25.scores(query)
        qvec = self.embedder.embed(query)
        vec = [cosine(qvec, v) for v in self._vectors]

        def ranking(scores: list[float]) -> list[int]:
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            return [i for i in order if scores[i] > 0][:candidate_pool]

        fused = reciprocal_rank_fusion([ranking(bm25), ranking(vec)], k=self.rrf_k)
        results = [SearchResult(chunk=self.chunks[i], score=s, bm25_score=bm25[i],
                                vector_score=vec[i], rrf_score=s)
                   for i, s in sorted(fused.items(), key=lambda kv: kv[1], reverse=True)]
        results = results[:candidate_pool]
        if use_rerank:
            results = rerank(query, results, source_boosts=source_boosts)
        return results[:top_k]

    # -- persistence --------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format": "citeguard-index", "version": 1,
                   "config": {"max_chars": self.max_chars,
                              "overlap_sentences": self.overlap_sentences,
                              "rrf_k": self.rrf_k,
                              "embedder_dim": getattr(self.embedder, "dim", None)},
                   "chunks": [c.to_dict() for c in self.chunks]}
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path, embedder: Embedder | None = None) -> "CiteGuardIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "citeguard-index":
            raise ValueError(f"not a citeguard index file: {path}")
        cfg = payload.get("config", {})
        if embedder is None and cfg.get("embedder_dim"):
            embedder = HashingEmbedder(dim=int(cfg["embedder_dim"]))
        idx = cls(embedder=embedder, max_chars=cfg.get("max_chars", 600),
                  overlap_sentences=cfg.get("overlap_sentences", 1),
                  rrf_k=cfg.get("rrf_k", 60))
        idx.chunks = [Chunk.from_dict(c) for c in payload.get("chunks", [])]
        idx._rebuild()
        return idx
