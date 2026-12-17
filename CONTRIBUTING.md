# Contributing

Thanks for your interest in CiteGuard RAG.

1. Fork the repo and create a branch.
2. Keep the core **stdlib-only** — optional integrations belong behind the
   `Embedder` / `Generator` protocols as extras, not hard dependencies.
3. Add or update tests in `tests/` for any behaviour change.
4. Run the suite before opening a PR:

   ```bash
   python -m unittest discover -s tests -v
   python examples/demo.py
   ```

5. Describe what changed and why; note any effect on verification
   strictness or eval metrics.

Bug reports with a minimal corpus + query that reproduces the issue are
especially welcome.
