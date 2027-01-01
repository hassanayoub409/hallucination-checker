import itertools

import numpy as np

from evaluate import auroc, flag_metrics


def test_auroc_matches_pairwise_definition():
    rng = np.random.default_rng(1)
    scores = rng.integers(0, 5, 40).astype(float)   # many ties
    labels = rng.random(40) < 0.3
    pos, neg = scores[labels], scores[~labels]
    brute = np.mean([1.0 if p > n else 0.5 if p == n else 0.0 for p, n in itertools.product(pos, neg)])
    assert np.isclose(auroc(scores, labels), brute)


def test_flag_metrics():
    m = flag_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["balanced_accuracy"] == 0.5
