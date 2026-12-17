"""Document ingestion: .txt/.md files (or directories of them) and strings."""
from __future__ import annotations
import time
from pathlib import Path
from typing import Iterable
from .models import Document

SUPPORTED = {".txt", ".md", ".markdown"}

def ingest_strings(items: dict[str, str]) -> list[Document]:
    return [Document(source=name, text=text, metadata={"kind": "string"})
            for name, text in items.items() if text.strip()]

def ingest_paths(paths: Iterable[str | Path]) -> list[Document]:
    docs: list[Document] = []
    for raw in paths:
        p = Path(raw)
        files = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED) \
            if p.is_dir() else [p]
        for f in files:
            if f.suffix.lower() not in SUPPORTED:
                raise ValueError(f"unsupported file type: {f} (supported: {sorted(SUPPORTED)})")
            text = f.read_text(encoding="utf-8", errors="replace")
            if text.strip():
                docs.append(Document(source=f.name, text=text,
                                     metadata={"kind": "file", "path": str(f),
                                               "modified": f.stat().st_mtime}))
    return docs
