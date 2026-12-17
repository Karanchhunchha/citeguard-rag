"""Citation verification.

Every claim sentence in an answer must (1) carry at least one
[source#chunk] citation, (2) cite a chunk that exists, and (3) be supported
by that chunk: at least `threshold` of the claim's content tokens must
appear in the cited chunk. This is a lexical support check — it catches
invented citations, missing citations and claims pasted from nowhere. It
cannot catch a fluent paraphrase that flips meaning while reusing words;
see README "Limitations".
"""
from __future__ import annotations
import re
from typing import Mapping
from .models import Chunk, ClaimVerdict, VerificationReport
from .text import content_tokens, split_sentences

CITATION_RE = re.compile(r"\[([^\[\]#]+#\d+)\]")

def extract_citations(text: str) -> list[str]:
    return CITATION_RE.findall(text)

def support_score(claim: str, chunk_text: str) -> float:
    claim_tokens = content_tokens(CITATION_RE.sub("", claim))
    if not claim_tokens:
        return 1.0
    return len(claim_tokens & content_tokens(chunk_text)) / len(claim_tokens)

def verify_answer(answer: str, chunks: Mapping[str, Chunk] | object,
                  *, threshold: float = 0.5) -> VerificationReport:
    """`chunks` is a {chunk_id: Chunk} mapping or an index with chunk_by_id."""
    def lookup(cid: str) -> Chunk | None:
        if isinstance(chunks, Mapping):
            return chunks.get(cid)
        return chunks.chunk_by_id(cid)  # type: ignore[attr-defined]

    verdicts: list[ClaimVerdict] = []
    for sentence, _, _ in split_sentences(answer):
        citations = extract_citations(sentence)
        clean = CITATION_RE.sub("", sentence).strip(" .")
        if not content_tokens(clean):
            continue  # not a claim (e.g. a heading fragment)
        if not citations:
            verdicts.append(ClaimVerdict(sentence, [], False, 0.0, "missing citation"))
            continue
        best, missing = 0.0, []
        for cid in citations:
            chunk = lookup(cid)
            if chunk is None:
                missing.append(cid)
            else:
                best = max(best, support_score(sentence, chunk.text))
        if missing and best == 0.0:
            verdicts.append(ClaimVerdict(sentence, citations, False, 0.0,
                                         f"cited chunk not found: {', '.join(missing)}"))
        elif best >= threshold:
            verdicts.append(ClaimVerdict(sentence, citations, True, best, "supported"))
        else:
            verdicts.append(ClaimVerdict(
                sentence, citations, False, best,
                f"weak support {best:.2f} < threshold {threshold:.2f}"))
    return VerificationReport(verdicts)
