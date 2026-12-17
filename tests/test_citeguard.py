import json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from citeguard import (CiteGuardIndex, Document, HashingEmbedder, answer_question,
                       chunk_document, cosine, evaluate, extract_citations,
                       reciprocal_rank_fusion, support_score, verify_answer)
from citeguard.bm25 import BM25Index
from citeguard.cli import main as cli_main
from citeguard.text import split_sentences, tokenize

DOCS = {
    "retrieval.md": "BM25 ranks documents by term frequency and inverse document frequency. "
                    "Hybrid retrieval combines BM25 with vector search using reciprocal rank fusion. "
                    "Reranking reorders candidate passages before generation.",
    "cooking.md": "Boil pasta in salted water for nine minutes. "
                  "Add tomato sauce and fresh basil leaves. Serve the pasta hot with cheese.",
    "space.md": "The Moon orbits Earth every twenty seven days. "
                "Mars has two small moons named Phobos and Deimos.",
}

def make_index():
    return CiteGuardIndex.from_strings(DOCS, max_chars=220)

class TestTextAndChunking(unittest.TestCase):
    def test_tokenize_drops_stopwords(self):
        self.assertEqual(tokenize("The cat and the dog"), ["cat", "dog"])
    def test_sentence_offsets_roundtrip(self):
        text = "First sentence here. Second one follows!"
        for s, a, b in split_sentences(text):
            self.assertEqual(text[a:b], s)
    def test_chunk_ids_and_offsets(self):
        doc = Document("a.md", DOCS["retrieval.md"])
        chunks = chunk_document(doc, max_chars=120)
        self.assertGreater(len(chunks), 1)
        for i, c in enumerate(chunks):
            self.assertEqual(c.chunk_id, f"a.md#{i}")
            self.assertIn(c.text.split(".")[0].strip()[:20], doc.text)
            self.assertLess(c.start, c.end)
    def test_chunk_overlap_repeats_sentence(self):
        doc = Document("a.md", " ".join(f"Sentence number {i} has some words here." for i in range(8)))
        chunks = chunk_document(doc, max_chars=120, overlap_sentences=1)
        self.assertGreater(len(chunks), 1)
        shared = [s for s in chunks[0].text.split(". ") if s.strip(". ") in chunks[1].text]
        self.assertTrue(shared)
    def test_empty_document_no_chunks(self):
        self.assertEqual(chunk_document(Document("x.md", "   ")), [])
    def test_invalid_max_chars(self):
        with self.assertRaises(ValueError):
            chunk_document(Document("x.md", "hello world."), max_chars=10)

class TestEmbeddingsAndBM25(unittest.TestCase):
    def test_embedding_deterministic(self):
        e = HashingEmbedder()
        self.assertEqual(e.embed("hybrid retrieval"), e.embed("hybrid retrieval"))
    def test_embedding_normalised(self):
        v = HashingEmbedder().embed("bm25 vector fusion")
        self.assertAlmostEqual(sum(x * x for x in v), 1.0, places=6)
    def test_cosine_self_is_one(self):
        v = HashingEmbedder().embed("citation verification")
        self.assertAlmostEqual(cosine(v, v), 1.0, places=6)
    def test_cosine_empty_is_zero(self):
        self.assertEqual(cosine([0.0, 0.0], [1.0, 0.0]), 0.0)
    def test_bm25_rare_term_scores_higher(self):
        idx = BM25Index(["cat dog cat", "cat bird", "fish fish fish"])
        self.assertGreater(idx.score("bird", 1), idx.score("bird", 0))
    def test_bm25_no_match_zero(self):
        self.assertEqual(BM25Index(["cat dog"]).score("zebra", 0), 0.0)
    def test_rrf_rewards_agreement(self):
        fused = reciprocal_rank_fusion([[0, 1, 2], [0, 2, 1]])
        self.assertEqual(max(fused, key=fused.get), 0)
        self.assertGreater(fused[1], fused[2] - 0.001)

class TestIndexSearch(unittest.TestCase):
    def setUp(self): self.index = make_index()
    def test_search_finds_relevant_source(self):
        r = self.index.search("how does BM25 rank documents", top_k=2)
        self.assertTrue(r); self.assertEqual(r[0].chunk.source, "retrieval.md")
    def test_search_cooking(self):
        self.assertEqual(self.index.search("boil pasta tomato sauce")[0].chunk.source, "cooking.md")
    def test_search_empty_query(self):
        self.assertEqual(self.index.search("the and of"), [])
    def test_search_scores_populated(self):
        r = self.index.search("reciprocal rank fusion")[0]
        self.assertGreater(r.bm25_score, 0); self.assertGreater(r.rrf_score, 0)
    def test_source_boost_changes_order(self):
        boosted = self.index.search("pasta sauce documents", top_k=3,
                                    source_boosts={"retrieval.md": 5.0})
        self.assertEqual(boosted[0].chunk.source, "retrieval.md")
    def test_add_strings_grows_index(self):
        n = len(self.index)
        self.index.add_strings({"new.md": "Quantum computers use qubits and superposition."})
        self.assertGreater(len(self.index), n)
        self.assertEqual(self.index.search("qubits superposition")[0].chunk.source, "new.md")
    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "idx.json"; self.index.save(p)
            loaded = CiteGuardIndex.load(p)
            self.assertEqual(len(loaded), len(self.index))
            self.assertEqual(loaded.search("BM25 rank")[0].chunk.chunk_id,
                             self.index.search("BM25 rank")[0].chunk.chunk_id)
    def test_load_rejects_foreign_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"; p.write_text(json.dumps({"hello": 1}))
            with self.assertRaises(ValueError): CiteGuardIndex.load(p)

class TestAnswerAndVerify(unittest.TestCase):
    def setUp(self): self.index = make_index()
    def test_answer_is_cited_and_faithful(self):
        ans = answer_question(self.index, "How does hybrid retrieval combine BM25 and vector search?")
        self.assertFalse(ans.refused)
        self.assertTrue(extract_citations(ans.text))
        self.assertEqual(ans.report.faithfulness, 1.0)
        self.assertEqual(ans.report.citation_coverage, 1.0)
    def test_refusal_when_no_evidence(self):
        ans = answer_question(self.index, "What is the stock price of zebras on Jupiter?")
        self.assertTrue(ans.refused)
    def test_verifier_flags_missing_citation(self):
        rep = verify_answer("BM25 ranks documents by term frequency.", self.index)
        self.assertEqual(rep.faithfulness, 0.0)
        self.assertIn("missing citation", rep.unsupported[0].reason)
    def test_verifier_flags_invented_chunk(self):
        rep = verify_answer("BM25 ranks documents [nope.md#9].", self.index)
        self.assertFalse(rep.claims[0].supported)
        self.assertIn("not found", rep.claims[0].reason)
    def test_verifier_flags_unsupported_claim_with_real_citation(self):
        cid = self.index.search("BM25")[0].chunk.chunk_id
        rep = verify_answer(f"The moon is made of green cheese [{cid}].", self.index)
        self.assertFalse(rep.claims[0].supported)
    def test_support_score_full_overlap(self):
        self.assertEqual(support_score("bm25 ranks documents", "bm25 ranks documents well"), 1.0)
    def test_metrics_partial(self):
        cid = self.index.search("BM25 ranks documents term frequency")[0].chunk.chunk_id
        rep = verify_answer(
            f"BM25 ranks documents by term frequency [{cid}]. Zebras fly to Jupiter nightly.",
            self.index)
        self.assertEqual(rep.total, 2)
        self.assertAlmostEqual(rep.faithfulness, 0.5)
        self.assertAlmostEqual(rep.citation_coverage, 0.5)
        self.assertGreater(rep.groundedness, 0.0)

class TestEvaluateAndCLI(unittest.TestCase):
    def setUp(self): self.index = make_index()
    def test_evaluate_perfect_on_easy_queries(self):
        res = evaluate(self.index, [
            {"query": "BM25 term frequency ranking", "relevant": ["retrieval.md"]},
            {"query": "boil pasta tomato sauce", "relevant": ["cooking.md"]},
            {"query": "Moon orbits Earth Phobos Deimos", "relevant": ["space.md"]}], k=2)
        self.assertEqual(res.mrr, 1.0)
        self.assertGreater(res.recall_at_k, 0.5)
        self.assertGreater(res.ndcg_at_k, 0.5)
    def test_evaluate_empty_raises(self):
        with self.assertRaises(ValueError): evaluate(self.index, [])
    def test_cli_index_query_eval(self):
        with tempfile.TemporaryDirectory() as d:
            corpus = Path(d) / "corpus"; corpus.mkdir()
            for name, text in DOCS.items(): (corpus / name).write_text(text)
            idx = str(Path(d) / "idx.json")
            self.assertEqual(cli_main(["index", str(corpus), "-o", idx]), 0)
            self.assertEqual(cli_main(["query", "How does BM25 rank documents?", "-i", idx]), 0)
            q = Path(d) / "q.json"
            q.write_text(json.dumps([{"query": "boil pasta", "relevant": ["cooking.md"]}]))
            self.assertEqual(cli_main(["eval", str(q), "-i", idx, "-k", "2"]), 0)
    def test_cli_missing_index_errors(self):
        self.assertEqual(cli_main(["query", "hi?", "-i", "/nonexistent/idx.json"]), 1)

if __name__ == "__main__":
    unittest.main()
