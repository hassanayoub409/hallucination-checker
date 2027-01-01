"""Sentence splitting with character offsets, and packing source sentences into chunks."""

import re
from dataclasses import dataclass

_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "inc", "ltd", "co",
    "corp", "gov", "sen", "rep", "gen", "col", "lt", "sgt", "capt", "no", "fig", "approx",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "u.s", "u.k", "u.n", "e.g", "i.e", "a.m", "p.m", "d.c",
}
_BOUNDARY = re.compile(r"[.!?]+[\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-Z0-9])")


@dataclass
class Span:
    text: str
    start: int
    end: int


def split_sentences(text):
    """Split into sentences, keeping (start, end) offsets into `text`.

    Line breaks always end a sentence (lists, headings, passages); within a line a
    sentence ends at . ! or ? followed by a capital or digit, unless the word before
    is a known abbreviation or a single initial ("J. K. Rowling").
    """
    spans = []
    for line in re.finditer(r"[^\n]+", text):
        start = line.start()
        for m in _BOUNDARY.finditer(line.group()):
            end = line.start() + m.start()
            word = re.search(r"([\w.]+)$", text[start:end + 1])
            w = word.group(1).rstrip(".").lower() if word else ""
            head = text[start:end + 1].strip()
            if w in _ABBREV or (len(w) == 1 and w.isalpha()) or re.fullmatch(r"\(?\w{1,3}[.)]", head):
                continue
            _add(spans, text, start, line.start() + m.end())
            start = line.start() + m.end()
        _add(spans, text, start, line.end())
    return spans


def _add(spans, text, start, end):
    chunk = text[start:end]
    lead = len(chunk) - len(chunk.lstrip())
    chunk = chunk.strip()
    if chunk:
        spans.append(Span(chunk, start + lead, start + lead + len(chunk)))


def is_claim(sentence):
    """Sentences that state something checkable.

    Skips lead-ins such as "Here is a summary:" and fragments under four words.
    """
    s = sentence.strip()
    return len(re.findall(r"\w+", s)) >= 4 and not s.endswith(":")


def make_windows(n_sentences, size):
    """Overlapping windows of `size` consecutive sentences (stride 1), as sentence-index lists."""
    if n_sentences <= size:
        return [list(range(n_sentences))] if n_sentences else []
    return [list(range(i, i + size)) for i in range(n_sentences - size + 1)]
