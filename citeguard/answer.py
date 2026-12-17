"""Extractive answer composer.

It can only say sentences that literally exist in retrieved chunks, each
followed by its [source#chunk] citation. If nothing relevant is retrieved
it refuses instead of guessing. Swap in an LLM via the Generator protocol
and run the same verifier over its output.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
from .models import SearchResult, VerificationReport
from .text import content_tokens, split_sentences
from .verify import verify_answer

REFUSAL = "I don't have enough evidence in the indexed documents to answer that."

@dataclass
class Answer:
    question: str
    text: str
    results: list[SearchResult]
    report: VerificationReport
    refused: bool = False

class ExtractiveComposer:
    """Default Generator implementation (offline, no API key)."""
    def __init__(self, max_sentences: int = 4, min_overlap: float = 0.2):
        self.max_sentences, self.min_overlap = max_sentences, min_overlap

    def generate(self, question: str, results: Sequence[SearchResult]) -> str:
        q = content_tokens(question)
        scored: list[tuple[float, int, str, str]] = []
        seen: set[str] = set()
        for rank, r in enumerate(results):
            for sentence, _, _ in split_sentences(r.chunk.text):
                key = sentence.lower()
                if key in seen or len(content_tokens(sentence)) < 3:
                    continue
                seen.add(key)
                overlap = len(q & content_tokens(sentence)) / len(q) if q else 0.0
                if overlap >= self.min_overlap:
                    scored.append((overlap - rank * 0.01, rank, sentence, r.chunk.citation))
        if not scored:
            return REFUSAL
        scored.sort(reverse=True)
        picked = sorted(scored[: self.max_sentences], key=lambda x: x[1])
        parts = []
        for _, _, sentence, citation in picked:
            s = sentence.rstrip()
            if not s.endswith((".", "!", "?")):
                s += "."
            parts.append(f"{s[:-1]} {citation}.")
        return " ".join(parts)

def answer_question(index, question: str, top_k: int = 5, *,
                    generator=None, threshold: float = 0.5,
                    source_boosts: dict[str, float] | None = None) -> Answer:
    results = index.search(question, top_k=top_k, source_boosts=source_boosts)
    gen = generator or ExtractiveComposer()
    text = gen.generate(question, results) if results else REFUSAL
    refused = text.strip() == REFUSAL
    report = VerificationReport([]) if refused else verify_answer(text, index, threshold=threshold)
    return Answer(question=question, text=text, results=results, report=report, refused=refused)
