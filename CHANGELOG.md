# Changelog

## [0.1.0] - 2026-12-17
### Added
- Sentence-aware chunking with overlap and source/offset metadata.
- BM25 index and deterministic hashing-vector embeddings (stdlib only).
- Hybrid retrieval via Reciprocal Rank Fusion plus reranking
  (coverage, phrase, source boost, recency).
- Extractive cited-answer composer with refusal on missing evidence.
- Citation verifier: missing / invented / weakly-supported claims,
  faithfulness, groundedness and citation-coverage metrics.
- Retrieval evaluation harness: recall@k, MRR, nDCG@k.
- JSON index persistence; `citeguard index|query|eval` CLI and
  `python -m citeguard`.
- Pluggable `Embedder` / `Generator` protocols; sample corpus, demo,
  eval queries and 32 unit tests.
