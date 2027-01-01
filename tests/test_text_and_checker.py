import numpy as np

from hallucination_checker.checker import CONTRADICTED, NOT_MENTIONED, SUPPORTED, Checker, Retriever
from hallucination_checker.data import label_sentence
from hallucination_checker.text import is_claim, make_windows, split_sentences


def test_split_sentences_keeps_offsets():
    text = 'Dr. Smith met J. K. Rowling in the U.S. on Jan. 5. "It was great," he said.\n1. Sales rose 3.5% to $4.2 billion! Why?'
    spans = split_sentences(text)
    assert [s.text for s in spans] == [
        "Dr. Smith met J. K. Rowling in the U.S. on Jan. 5.", '"It was great," he said.',
        "1. Sales rose 3.5% to $4.2 billion!", "Why?"]
    assert all(text[s.start:s.end] == s.text for s in spans)


def test_is_claim_and_windows():
    assert not is_claim("Here is a short summary of the article:")
    assert not is_claim("In short.")
    assert is_claim("The plant was closed on Friday.")
    assert make_windows(5, 3) == [[0, 1, 2], [1, 2, 3], [2, 3, 4]]
    assert make_windows(2, 3) == [[0, 1]]
    assert make_windows(0, 3) == []


def test_sentence_labels_from_spans():
    span = split_sentences("Prices rose. Five people died.")[1]
    conflict = {"start": 18, "end": 22, "label_type": "Evident Conflict"}
    baseless = {"start": 13, "end": 17, "label_type": "Subtle Baseless Info"}
    elsewhere = {"start": 0, "end": 5, "label_type": "Evident Conflict"}
    assert label_sentence(span, [conflict, baseless]) == "contradicted"
    assert label_sentence(span, [baseless]) == "not mentioned"
    assert label_sentence(span, [elsewhere]) == "supported"


def test_retriever_prefers_rare_shared_words():
    windows = ["The company said sales rose.", "Listeria was found in Oklahoma.", "The company said little."]
    assert Retriever(windows).top("Listeria closed the company's Oklahoma plant.", 1) == [1]


class FakeScorer:
    """Entailment if the claim appears word for word in the window; contradiction if it contains 'not'."""

    def __call__(self, pairs, progress=None):
        out = []
        for evidence, claim in pairs:
            if claim.rstrip(".") in evidence:
                out.append([0.9, 0.05, 0.05])
            elif " not " in claim:
                out.append([0.05, 0.05, 0.9])
            else:
                out.append([0.1, 0.8, 0.1])
        return np.array(out)


def test_checker_verdicts():
    settings = {"window_sentences": 2, "top_windows": 3, "support_threshold": 0.5,
                "contradiction_threshold": 0.5}
    source = "The plant in Oklahoma closed on Friday. No illnesses were reported. Sales fell."
    text = "Here is the summary:\nThe plant in Oklahoma closed on Friday. The plant did not close at all. The CEO resigned last week."
    report = Checker(FakeScorer(), settings).check(source, text)
    assert [c.verdict for c in report.claims] == [SUPPORTED, CONTRADICTED, NOT_MENTIONED]
    assert [s.text for s in report.skipped] == ["Here is the summary:"]
    best = report.claims[0]
    assert "Oklahoma closed on Friday" in report.window_text(best.best_window)
    assert report.counts() == {SUPPORTED: 1, CONTRADICTED: 1, NOT_MENTIONED: 1}
