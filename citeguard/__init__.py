"""CiteGuard RAG — offline-first hybrid retrieval with citation
verification and faithfulness evaluation. Stdlib only, no API key."""
from .answer import Answer, ExtractiveComposer, answer_question
from .bm25 import BM25Index
from .chunking import chunk_document, chunk_documents
from .embeddings import HashingEmbedder, cosine
from .evaluate import EvalResult, evaluate, load_labelled
from .index import CiteGuardIndex, reciprocal_rank_fusion
from .ingest import ingest_paths, ingest_strings
from .models import Chunk, ClaimVerdict, Document, SearchResult, VerificationReport
from .protocols import Embedder, Generator
from .rerank import rerank
from .verify import extract_citations, support_score, verify_answer

__version__ = "0.1.0"
__all__ = ["Answer", "BM25Index", "Chunk", "CiteGuardIndex", "ClaimVerdict",
           "Document", "Embedder", "EvalResult", "ExtractiveComposer", "Generator",
           "HashingEmbedder", "SearchResult", "VerificationReport",
           "answer_question", "chunk_document", "chunk_documents", "cosine",
           "evaluate", "extract_citations", "ingest_paths", "ingest_strings",
           "load_labelled", "reciprocal_rank_fusion", "rerank", "support_score",
           "verify_answer", "__version__"]
