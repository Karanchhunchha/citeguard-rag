"""Reranking: blend RRF with query-token coverage of the chunk, an exact
phrase bonus, optional per-source boosts, and a small recency bonus when a
chunk carries a `modified` timestamp in its metadata."""
from __future__ import annotations
import time
from .models import SearchResult
from .text import content_tokens, tokenize

def rerank(query: str, results: list[SearchResult], *,
           source_boosts: dict[str, float] | None = None,
           now: float | None = None) -> list[SearchResult]:
    if not results:
        return results
    q_tokens = content_tokens(query)
    phrase = " ".join(tokenize(query, keep_stopwords=True))
    max_rrf = max(r.rrf_score for r in results) or 1.0
    now = time.time() if now is None else now
    for r in results:
        coverage = (len(q_tokens & content_tokens(r.chunk.text)) / len(q_tokens)) if q_tokens else 0.0
        phrase_bonus = 0.15 if phrase and phrase in " ".join(
            tokenize(r.chunk.text, keep_stopwords=True)) else 0.0
        boost = (source_boosts or {}).get(r.chunk.source, 0.0)
        modified = r.chunk.metadata.get("modified")
        recency = 0.0
        if isinstance(modified, (int, float)):
            age_days = max(0.0, (now - float(modified)) / 86400.0)
            recency = 0.05 / (1.0 + age_days / 30.0)  # decays over ~a month
        r.rerank_score = 0.55 * (r.rrf_score / max_rrf) + 0.30 * coverage \
            + phrase_bonus + boost + recency
        r.score = r.rerank_score
    return sorted(results, key=lambda r: r.rerank_score, reverse=True)
