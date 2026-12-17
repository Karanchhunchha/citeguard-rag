"""Pluggable interfaces. Defaults work fully offline; swap in a real
embedder (e.g. sentence-transformers, an API model) or LLM generator by
implementing these protocols — no other code changes needed.

Example (bring your own embedder)::

    class MyEmbedder:
        dim = 384
        def embed(self, text: str) -> list[float]: ...
        def embed_batch(self, texts: list[str]) -> list[list[float]]: ...

    index = CiteGuardIndex(embedder=MyEmbedder())

An LLM generator receives ONLY retrieved chunks and must return text whose
claim sentences end with [source#chunk] citations; the verifier then checks
it exactly as it checks the built-in extractive composer.
"""
from __future__ import annotations
from typing import Protocol, runtime_checkable, Sequence
from .models import SearchResult

@runtime_checkable
class Embedder(Protocol):
    dim: int
    def embed(self, text: str) -> list[float]: ...
    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]: ...

@runtime_checkable
class Generator(Protocol):
    def generate(self, question: str, results: Sequence[SearchResult]) -> str: ...
