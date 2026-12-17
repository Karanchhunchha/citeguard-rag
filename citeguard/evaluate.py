"""Retrieval evaluation harness: recall@k, MRR, nDCG@k on labelled queries.

Labelled query format (JSON list or Python dicts)::

    {"query": "how does bm25 rank?", "relevant": ["retrieval.md#0", "retrieval.md"]}
A relevant entry may be a chunk id (exact) or a source name (any chunk of
that source counts, graded 1).
"""
from __future__ import annotations
import json, math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

@dataclass
class EvalResult:
    k: int
    queries: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    per_query: list[dict[str, Any]]
    def summary(self) -> dict[str, Any]:
        return {"k": self.k, "queries": self.queries,
                "recall@k": round(self.recall_at_k, 4), "mrr": round(self.mrr, 4),
                "ndcg@k": round(self.ndcg_at_k, 4)}

def _is_relevant(chunk, relevant: set[str]) -> bool:
    return chunk.chunk_id in relevant or chunk.source in relevant

def evaluate(index, labelled: list[dict[str, Any]], k: int = 5) -> EvalResult:
    if not labelled:
        raise ValueError("no labelled queries provided")
    recalls, rrs, ndcgs, per_query = [], [], [], []
    for item in labelled:
        relevant = set(item["relevant"])
        results = index.search(item["query"], top_k=k)
        # Each relevant target (chunk id or source) counts once, even if
        # several retrieved chunks match the same source.
        hits, matched = [], set()
        for r in results:
            targets = {x for x in (r.chunk.chunk_id, r.chunk.source) if x in relevant}
            hits.append(1 if targets - matched else 0)
            matched |= targets
        recall = len(matched) / max(1, len(relevant))
        rr = next((1.0 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
        dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
        ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
        ndcg = dcg / ideal if ideal else 0.0
        recalls.append(recall); rrs.append(rr); ndcgs.append(ndcg)
        per_query.append({"query": item["query"], "recall@k": round(recall, 4),
                          "rr": round(rr, 4), "ndcg@k": round(ndcg, 4),
                          "retrieved": [r.chunk.chunk_id for r in results]})
    n = len(labelled)
    return EvalResult(k=k, queries=n, recall_at_k=sum(recalls) / n,
                      mrr=sum(rrs) / n, ndcg_at_k=sum(ndcgs) / n, per_query=per_query)

def load_labelled(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all("query" in d and "relevant" in d for d in data):
        raise ValueError("eval file must be a JSON list of {query, relevant} objects")
    return data
