# CiteGuard RAG

![Python](https://img.shields.io/badge/python-%3E%3D3.10-blue)
![Dependencies](https://img.shields.io/badge/dependencies-stdlib%20only-green)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-32%20passing-brightgreen)
[![CI](https://github.com/Karanchhunchha/citeguard-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Karanchhunchha/citeguard-rag/actions/workflows/ci.yml)

**Offline-first hybrid retrieval with citation verification and faithfulness evaluation.** No API key, no third-party packages — pure Python ≥ 3.10 standard library.

Most RAG demos stop at "retrieve chunks, prompt an LLM, print the answer." CiteGuard adds the part that decides whether the answer can be trusted: every claim sentence must carry a `[source#chunk]` citation, the cited chunk must exist, and it must actually support the claim — otherwise the claim is flagged as unsupported. Retrieval quality is measured, not vibes: recall@k, MRR and nDCG on labelled queries.

## Why citations fail in RAG

- **Missing citations** — a fluent sentence with no evidence attached.
- **Invented citations** — `[policy.md#7]` looks precise, but chunk 7 doesn't exist.
- **Decorative citations** — the chunk exists but says something else; the citation is theatre.
- **Retrieval misses** — the right passage was never retrieved, so no citation could have saved the answer. This is why retrieval is evaluated separately from generation.

CiteGuard checks the first three mechanically on every answer, and gives you the harness to measure the fourth.

## Architecture

```mermaid
flowchart LR
    A[txt / md files<br/>or strings] --> B[Sentence-aware<br/>chunking + overlap]
    B --> C[BM25 index]
    B --> D[Hashing-vector<br/>embeddings]
    C --> E[Reciprocal Rank<br/>Fusion]
    D --> E
    E --> F[Rerank: coverage,<br/>phrase, source boost,<br/>recency]
    F --> G[Extractive composer<br/>cited sentences only]
    G --> H[Citation verifier]
    H --> I[Faithfulness /<br/>groundedness report]
    F --> J[Eval harness<br/>recall@k · MRR · nDCG]
```

## Quickstart

```bash
git clone https://github.com/Karanchhunchha/citeguard-rag.git && cd citeguard-rag
python -m citeguard index examples/corpus -o citeguard-index.json
python -m citeguard query "How does hybrid retrieval combine BM25 and vector search?"
python -m citeguard eval examples/eval_queries.json -k 3
python examples/demo.py
```

Real output:

```text
$ python -m citeguard index examples/corpus -o citeguard-index.json
Indexed 6 chunks from 5 source(s): agents.md, chunking.md, citations.md, evaluation.md, retrieval.md
Saved index -> citeguard-index.json

$ python -m citeguard query "How does hybrid retrieval combine BM25 and vector search?"
Hybrid retrieval combines BM25 and vector search so exact keywords and semantic similarity both contribute [retrieval.md#0]. Dense vector retrieval embeds text into vectors and compares them with cosine similarity, which helps when the query uses different words than the document [retrieval.md#0].

Verification: faithfulness=1.0 groundedness=1.0 citation_coverage=1.0 (2/2 claims supported)

$ python -m citeguard eval examples/eval_queries.json -k 3
Queries: 6  k=3
recall@3 = 1.0000
MRR       = 1.0000
nDCG@3   = 1.0000
```

(The sample corpus is small and the labelled queries match it closely — treat those 1.0s as "the harness works", not as a benchmark claim. Point it at your own corpus and queries.)

Ask something the corpus can't answer and it refuses instead of guessing:

```text
Q: What is the capital of France?
A: I don't have enough evidence in the indexed documents to answer that.
```

`query` exits non-zero (2) when any claim is unsupported, so it can gate a CI pipeline. `--json` is available on `query` and `eval`.

## How hybrid retrieval + verification works

1. **Chunking** — documents are split on sentence boundaries (dots inside citations like `[retrieval.md#0]` and decimals don't split), packed up to `max_chars`, with configurable sentence overlap. Each chunk keeps its source and character offsets, so a citation points at an exact passage.
2. **BM25** — Okapi BM25 with Robertson IDF over content tokens. Exact keywords, rare terms, names and IDs rank well.
3. **Hashing vectors** — tokens and bigrams are hashed (BLAKE2b) into a 256-dim signed vector, L2-normalised, compared by cosine. Deterministic, offline, zero downloads. This captures lexical overlap in vector form — it is **not** a semantic embedding model (see Limitations).
4. **Fusion** — Reciprocal Rank Fusion merges the BM25 and vector rankings: `score(d) = Σ 1 / (60 + rank(d))`. Rank-based fusion needs no score calibration between the two systems.
5. **Reranking** — the candidate pool is rescored by normalised RRF + query-token coverage + exact-phrase bonus + optional per-source boosts + a small recency decay from file modification time.
6. **Extractive composition** — the default generator can only emit sentences that literally exist in retrieved chunks, each followed by its citation. No evidence → refusal.
7. **Verification** — each claim sentence is checked: citation present? cited chunk exists? ≥ `threshold` (default 0.5) of the claim's content tokens present in the cited chunk? Failures are reported with a reason (`missing citation`, `cited chunk not found`, `weak support 0.25 < threshold 0.50`).

## Metrics, explained

| Metric | Question it answers |
|---|---|
| **Faithfulness** | Fraction of claim sentences supported by their cited chunk. 1.0 = every claim checks out. |
| **Groundedness** | Mean support score across claims — how *strongly* evidence backs each claim, not just yes/no. |
| **Citation coverage** | Fraction of claims carrying at least one citation. |
| **recall@k** | Of the known-relevant sources, how many appear in the top k results? |
| **MRR** | How high is the *first* relevant result? (1/rank, averaged over queries.) |
| **nDCG@k** | Are relevant results ranked near the top, with lower ranks discounted logarithmically? |

Labelled queries are JSON: `[{"query": "...", "relevant": ["retrieval.md"]}]` — a relevant entry may be a source name or an exact chunk id like `retrieval.md#0`.

## Python API

```python
from citeguard import CiteGuardIndex, answer_question, evaluate, verify_answer

index = CiteGuardIndex.from_paths(["docs/"])          # or .from_strings({...})
index.save("citeguard-index.json")                    # plain JSON, rebuilt on load

ans = answer_question(index, "What does citation verification check?")
print(ans.text)
print(ans.report.summary())
# {'claims': 3, 'supported': 3, 'unsupported': 0, 'faithfulness': 1.0,
#  'groundedness': 1.0, 'citation_coverage': 1.0}

# Verify ANY answer text (e.g. from your own LLM) against the index:
report = verify_answer("The moon is made of cheese [citations.md#0].", index)
print(report.unsupported[0].reason)  # weak support ... < threshold 0.50
```

### Bring your own embedder / LLM

Defaults work offline, but both are pluggable via `typing.Protocol` interfaces (`citeguard/protocols.py`):

```python
class MyEmbedder:            # e.g. sentence-transformers or an API model
    dim = 384
    def embed(self, text: str) -> list[float]: ...
    def embed_batch(self, texts): ...

index = CiteGuardIndex(embedder=MyEmbedder())
```

A custom `Generator` receives only the retrieved chunks and must return claim sentences ending in `[source#chunk]` citations — the verifier then checks its output exactly as it checks the built-in composer. That is the intended production shape: **LLM for fluency, CiteGuard for proof.**

## Project layout

```text
citeguard/          package: chunking, bm25, embeddings, index (RRF),
                    rerank, answer, verify, evaluate, cli, protocols
examples/corpus/    5 sample documents (retrieval, chunking, citations,
                    evaluation, agents)
examples/demo.py    end-to-end demo incl. verifier catching a fabrication
examples/eval_queries.json
tests/              32 unittest tests
```

## Tests

```bash
python -m unittest discover -s tests -v
# Ran 32 tests ... OK
```

## Limitations (honest list)

- **Hashing embeddings are lexical, not semantic.** "Car" won't match "automobile" unless BM25 tokens overlap. For real semantic recall, plug in a proper embedder via the protocol.
- **Verification is lexical.** Token-overlap support catches missing/invented/decorative citations and claims from nowhere. It cannot catch a paraphrase that flips meaning while reusing the same words ("X is safe" cited to "X is not safe" — negation is a stopword-level problem). An NLI/entailment model behind the same interface is the upgrade path.
- **Extractive answers are verbatim sentences**, so they read like excerpts, not prose. That's deliberate for the offline default; use a Generator for fluency.
- **In-memory, single-process.** The JSON index suits small/medium corpora and teaching; it is not a vector database and does no ANN search — every query scans all chunks.
- English-oriented tokenisation and stopwords; `.txt`/`.md` ingestion only (no PDF parsing in stdlib).

## Roadmap

- [ ] Optional NLI-based entailment verifier behind the same report format
- [ ] sentence-transformers / API embedder adapters as optional extras
- [ ] PDF ingestion extra, per-source metadata filters in search
- [ ] Answer-level eval: faithfulness over a labelled QA set in CI
- [ ] Incremental indexing (add/remove documents without full rebuild)

## Author

**Karan Chhunchha** — M.Sc. (CA & IT) student and aspiring AI engineer, building AI systems in public. GitHub: [@Karanchhunchha](https://github.com/Karanchhunchha)

## License

MIT — see [LICENSE](LICENSE).
