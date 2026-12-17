"""Sentence-aware chunking with overlap and source offsets."""
from __future__ import annotations
from .models import Document, Chunk
from .text import split_sentences

def chunk_document(doc: Document, max_chars: int = 600, overlap_sentences: int = 1) -> list[Chunk]:
    if max_chars < 50:
        raise ValueError("max_chars must be >= 50")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")
    sentences = split_sentences(doc.text)
    if not sentences:
        return []
    chunks: list[Chunk] = []
    i = 0
    while i < len(sentences):
        start = sentences[i][1]
        j = i
        # Grow until adding next sentence would exceed max_chars (always >=1 sentence).
        while j + 1 < len(sentences) and sentences[j + 1][2] - start <= max_chars:
            j += 1
        end = sentences[j][2]
        text = doc.text[start:end].strip()
        idx = len(chunks)
        chunks.append(Chunk(
            chunk_id=f"{doc.source}#{idx}", source=doc.source, index=idx,
            text=text, start=start, end=end,
            metadata=dict(doc.metadata)))
        if j >= len(sentences) - 1:
            break
        # Step forward, keeping `overlap_sentences` sentences of overlap,
        # but always make progress.
        i = max(i + 1, j + 1 - overlap_sentences)
    return chunks

def chunk_documents(docs, **kw) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, **kw))
    return out
