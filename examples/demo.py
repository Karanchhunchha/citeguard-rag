"""End-to-end demo: index the sample corpus, ask cited questions, show the
verifier catching a fabricated claim, and run the evaluation harness.

Run from the repo root:  python examples/demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from citeguard import CiteGuardIndex, answer_question, evaluate, load_labelled, verify_answer

HERE = Path(__file__).resolve().parent

def main() -> None:
    index = CiteGuardIndex.from_paths([HERE / "corpus"])
    print(f"Indexed {len(index)} chunks from {len({c.source for c in index.chunks})} documents\n")

    for question in [
        "How does hybrid retrieval combine BM25 and vector search?",
        "What does citation verification check?",
        "What is the capital of France?",  # not in corpus -> refusal, not a guess
    ]:
        ans = answer_question(index, question)
        print(f"Q: {question}")
        print(f"A: {ans.text}")
        if not ans.refused:
            print(f"   verification: {ans.report.summary()}")
        print()

    # The verifier catches claims the corpus never made, even with a citation.
    fake = "BM25 was invented on Mars in 2099 [retrieval.md#0]. The moon is made of cheese."
    report = verify_answer(fake, index)
    print("Verifier on a fabricated answer:")
    for c in report.claims:
        print(f"  supported={c.supported} score={c.support_score:.2f} :: {c.claim} ({c.reason})")
    print(f"  summary: {report.summary()}\n")

    result = evaluate(index, load_labelled(HERE / "eval_queries.json"), k=3)
    print(f"Retrieval evaluation: {result.summary()}")

if __name__ == "__main__":
    main()
