"""Claim-by-claim checking of an AI-written text against its source.

1. The source is split into sentences and overlapping windows of a few sentences.
   (NLI models are trained on short premises; given a whole article their
   entailment scores collapse, and single sentences miss facts that span two.)
2. Retrieve: for each claim (a sentence of the AI text), the windows sharing the
   most informative words with it are kept.
3. Verify: the NLI Transformer scores each (window, claim) pair as entailment,
   neutral or contradiction, and a rule turns the best scores into a verdict:

    supported       best entailment >= support_threshold
    contradicted    otherwise, if best contradiction >= contradiction_threshold
    not mentioned   otherwise

Window size, number of windows and both thresholds are tuned on RAGTruth's
training split (evaluate.py --tune).
"""

import json
import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .baselines import content_words
from .paths import ROOT
from .text import is_claim, make_windows, split_sentences
from .transformer import softmax

SETTINGS_PATH = ROOT / "results" / "settings.json"
DEFAULT_SETTINGS = {"window_sentences": 3, "top_windows": 8,
                    "support_threshold": 0.5, "contradiction_threshold": 0.5}

SUPPORTED, CONTRADICTED, NOT_MENTIONED = "supported", "contradicted", "not mentioned"


def load_settings():
    settings = dict(DEFAULT_SETTINGS)
    if SETTINGS_PATH.exists():
        settings.update(json.loads(SETTINGS_PATH.read_text())["checker"])
    return settings


class NumpyScorer:
    """Scores (evidence, claim) pairs with the NumPy Transformer."""

    def __init__(self, model, tokenizer, max_batch_tokens=4096):
        self.model, self.tokenizer = model, tokenizer
        self.max_batch_tokens = max_batch_tokens
        names = model.labels
        self.order = [names.index("entailment"), names.index("neutral"), names.index("contradiction")]

    def __call__(self, pairs, progress=None):
        """Returns (n, 3) probabilities ordered [entailment, neutral, contradiction]."""
        lengths = [self.tokenizer.count(e) + self.tokenizer.count(c) for e, c in pairs]
        order = np.argsort(lengths)[::-1]
        out = np.zeros((len(pairs), 3), dtype=np.float32)
        done = 0
        for batch in batches(order, lengths, self.max_batch_tokens):
            ids, _ = self.tokenizer.batch([pairs[i] for i in batch])
            out[batch] = softmax(self.model(ids))[:, self.order]
            done += len(batch)
            if progress:
                progress(done, len(pairs))
        return out


def batches(order, lengths, max_tokens):
    """Group pair indices (longest first) so that batch size x padded length stays under max_tokens."""
    batch, width = [], 0
    for i in order:
        w = max(width, lengths[i] + 4)
        if batch and w * (len(batch) + 1) > max_tokens:
            yield batch
            batch, w = [], lengths[i] + 4
        batch.append(i)
        width = w
    if batch:
        yield batch


class Retriever:
    """Ranks source windows by the summed IDF of the content words they share with a claim."""

    def __init__(self, window_texts):
        self.words = [set(content_words(t)) for t in window_texts]
        df = Counter(w for ws in self.words for w in ws)
        n = len(window_texts)
        self.idf = {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()}

    def top(self, claim, k):
        claim_words = set(content_words(claim))
        scores = [sum(self.idf[w] for w in claim_words & ws) for ws in self.words]
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return order[:k]


@dataclass
class Claim:
    text: str
    start: int
    end: int
    windows: list              # indices of the source windows it was compared with
    probs: np.ndarray          # (len(windows), 3): entailment, neutral, contradiction
    verdict: str = ""
    best: int = 0              # position in `windows` of the window that decided the verdict

    @property
    def support(self):
        return float(self.probs[:, 0].max())

    @property
    def contradiction(self):
        return float(self.probs[:, 2].max())

    @property
    def best_window(self):
        return self.windows[self.best]


@dataclass
class Report:
    source: str
    text: str
    sentences: list                 # source sentences (Span)
    windows: list                   # lists of sentence indices
    claims: list = field(default_factory=list)
    skipped: list = field(default_factory=list)   # AI sentences that are not claims

    def window_text(self, i):
        idx = self.windows[i]
        return self.source[self.sentences[idx[0]].start:self.sentences[idx[-1]].end]

    def counts(self):
        out = {SUPPORTED: 0, CONTRADICTED: 0, NOT_MENTIONED: 0}
        for c in self.claims:
            out[c.verdict] += 1
        return out


class Checker:
    def __init__(self, scorer, settings=None):
        self.scorer = scorer
        self.settings = settings or load_settings()

    def check(self, source, text, progress=None):
        st = self.settings
        sentences = split_sentences(source)
        report = Report(source, text, sentences, make_windows(len(sentences), st["window_sentences"]))
        texts = [report.window_text(i) for i in range(len(report.windows))]
        claims = []
        for s in split_sentences(text):
            (claims if is_claim(s.text) else report.skipped).append(s)
        if not texts:
            claims, report.skipped = [], report.skipped + claims
        retriever = Retriever(texts) if texts else None
        picked = [retriever.top(s.text, st["top_windows"]) for s in claims] if retriever else []
        pairs = [(texts[w], s.text) for s, ws in zip(claims, picked) for w in ws]
        probs = self.scorer(pairs, progress) if pairs else np.zeros((0, 3))
        k = 0
        for s, ws in zip(claims, picked):
            claim = Claim(s.text, s.start, s.end, ws, probs[k:k + len(ws)])
            k += len(ws)
            self.decide(claim)
            report.claims.append(claim)
        return report

    def decide(self, claim):
        st = self.settings
        if claim.support >= st["support_threshold"]:
            claim.verdict, claim.best = SUPPORTED, int(claim.probs[:, 0].argmax())
        elif claim.contradiction >= st["contradiction_threshold"]:
            claim.verdict, claim.best = CONTRADICTED, int(claim.probs[:, 2].argmax())
        else:
            claim.verdict, claim.best = NOT_MENTIONED, int(claim.probs[:, 0].argmax())
        return claim.verdict
