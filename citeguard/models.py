"""Core data models."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any

@dataclass
class Document:
    source: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class Chunk:
    chunk_id: str          # e.g. "guide.md#0"
    source: str
    index: int
    text: str
    start: int             # char offset in source document
    end: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        return f"[{self.chunk_id}]"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Chunk":
        return cls(**d)

@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0

    @property
    def citation(self) -> str:
        return self.chunk.citation

@dataclass
class ClaimVerdict:
    claim: str
    citations: list[str]
    supported: bool
    support_score: float
    reason: str

@dataclass
class VerificationReport:
    claims: list[ClaimVerdict]
    @property
    def total(self) -> int: return len(self.claims)
    @property
    def supported_count(self) -> int: return sum(1 for c in self.claims if c.supported)
    @property
    def unsupported(self) -> list[ClaimVerdict]: return [c for c in self.claims if not c.supported]
    @property
    def faithfulness(self) -> float:
        return self.supported_count / self.total if self.total else 1.0
    @property
    def groundedness(self) -> float:
        if not self.claims: return 1.0
        return sum(c.support_score for c in self.claims) / len(self.claims)
    @property
    def citation_coverage(self) -> float:
        if not self.claims: return 1.0
        return sum(1 for c in self.claims if c.citations) / len(self.claims)
    def summary(self) -> dict[str, Any]:
        return {"claims": self.total, "supported": self.supported_count,
                "unsupported": len(self.unsupported),
                "faithfulness": round(self.faithfulness, 4),
                "groundedness": round(self.groundedness, 4),
                "citation_coverage": round(self.citation_coverage, 4)}
