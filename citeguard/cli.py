"""CLI: citeguard index | query | eval  (also `python -m citeguard`)."""
from __future__ import annotations
import argparse, json, sys
from .answer import answer_question
from .evaluate import evaluate, load_labelled
from .index import CiteGuardIndex

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="citeguard",
        description="Offline-first hybrid RAG with citation verification.")
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("index", help="index .txt/.md files or directories")
    pi.add_argument("paths", nargs="+")
    pi.add_argument("-o", "--output", default="citeguard-index.json")
    pi.add_argument("--max-chars", type=int, default=600)
    pi.add_argument("--overlap", type=int, default=1)

    pq = sub.add_parser("query", help="ask a question, get a cited, verified answer")
    pq.add_argument("question")
    pq.add_argument("-i", "--index", default="citeguard-index.json")
    pq.add_argument("-k", "--top-k", type=int, default=5)
    pq.add_argument("--threshold", type=float, default=0.5)
    pq.add_argument("--json", action="store_true", dest="as_json")

    pe = sub.add_parser("eval", help="recall@k / MRR / nDCG on labelled queries")
    pe.add_argument("queries", help="JSON list of {query, relevant}")
    pe.add_argument("-i", "--index", default="citeguard-index.json")
    pe.add_argument("-k", type=int, default=5)
    pe.add_argument("--json", action="store_true", dest="as_json")
    return p

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "index":
            idx = CiteGuardIndex(max_chars=args.max_chars, overlap_sentences=args.overlap)
            n = idx.add_paths(args.paths)
            idx.save(args.output)
            sources = sorted({c.source for c in idx.chunks})
            print(f"Indexed {n} chunks from {len(sources)} source(s): {', '.join(sources)}")
            print(f"Saved index -> {args.output}")
            return 0
        idx = CiteGuardIndex.load(args.index)
        if args.command == "query":
            ans = answer_question(idx, args.question, top_k=args.top_k, threshold=args.threshold)
            if args.as_json:
                print(json.dumps({"question": ans.question, "answer": ans.text,
                                  "refused": ans.refused,
                                  "verification": ans.report.summary(),
                                  "unsupported": [c.claim for c in ans.report.unsupported],
                                  "sources": [r.chunk.chunk_id for r in ans.results]},
                                 indent=2))
            else:
                print(ans.text)
                if not ans.refused:
                    s = ans.report.summary()
                    print(f"\nVerification: faithfulness={s['faithfulness']} "
                          f"groundedness={s['groundedness']} "
                          f"citation_coverage={s['citation_coverage']} "
                          f"({s['supported']}/{s['claims']} claims supported)")
                    for c in ans.report.unsupported:
                        print(f"  UNSUPPORTED: {c.claim} ({c.reason})")
            return 0 if (ans.refused or not ans.report.unsupported) else 2
        if args.command == "eval":
            result = evaluate(idx, load_labelled(args.queries), k=args.k)
            if args.as_json:
                print(json.dumps({**result.summary(), "per_query": result.per_query}, indent=2))
            else:
                s = result.summary()
                print(f"Queries: {s['queries']}  k={s['k']}")
                print(f"recall@{s['k']} = {s['recall@k']:.4f}")
                print(f"MRR       = {s['mrr']:.4f}")
                print(f"nDCG@{s['k']}   = {s['ndcg@k']:.4f}")
            return 0
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 1

if __name__ == "__main__":
    raise SystemExit(main())
