"""Tokenisation and sentence splitting (stdlib only)."""
from __future__ import annotations
import re

STOPWORDS = frozenset("""
a an the and or but if then else when while of at by for with about against between
into through during before after above below to from up down in out on off over under
again further once here there all any both each few more most other some such no nor
not only own same so than too very can will just should now i you he she it we they
me him her us them my your his its our their this that these those am is are was were
be been being have has had having do does did doing would could shall may might must
as what how why when where which who whom whose""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
# A sentence ends at . ! or ? followed by whitespace/end -- so dots inside
# citations like [retrieval.md#0] and decimals like 3.14 do not split.
_SENT = re.compile(r".*?[.!?]+(?=\s|$)|[^\n]+$", re.M)

def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    return toks if keep_stopwords else [t for t in toks if t not in STOPWORDS]

def split_sentences(text: str) -> list[tuple[str, int, int]]:
    """Return (sentence, start, end) with offsets into *text*."""
    out: list[tuple[str, int, int]] = []
    for m in _SENT.finditer(text):
        s = m.group(0).strip()
        if not s:
            continue
        start = text.find(s, m.start())
        out.append((s, start, start + len(s)))
    return out

def content_tokens(text: str) -> set[str]:
    return set(tokenize(text))
