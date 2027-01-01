"""Measure the checker on RAGTruth.

  python evaluate.py --tune    pick model, window size and thresholds on a dev sample of
                               RAGTruth's *train* split -> results/settings.json
  python evaluate.py           score the held-out *test* split -> results/results.json

Scoring uses PyTorch for speed (about 5x faster than NumPy on a CPU) when it is
installed; tests/test_parity.py shows both engines give the same probabilities, and
the test run re-checks a sample of responses with the NumPy engine.
"""

import argparse
import json
import random
import time
from collections import Counter, defaultdict

import numpy as np

from hallucination_checker import data
from hallucination_checker.baselines import content_words, overlap_support
from hallucination_checker.checker import (CONTRADICTED, NOT_MENTIONED, SUPPORTED,
                                           SETTINGS_PATH, Checker, NumpyScorer, batches)
from hallucination_checker.paths import RESULTS_PATH, ROOT
from hallucination_checker.weights import download, is_downloaded, load_model, load_tokenizer

CANDIDATES = ["cross-encoder/nli-distilroberta-base", "cross-encoder/nli-MiniLM2-L6-H768"]
DEV_SOURCES = 50
TOP_WINDOWS = 8
TASKS = ["Summary", "QA"]
CACHE = ROOT / "results" / "cache"


class TorchScorer:
    def __init__(self, repo, tokenizer):
        import torch
        from transformers import AutoModelForSequenceClassification
        from hallucination_checker.weights import model_dir
        torch.set_num_threads(4)
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir(repo)).eval().to(self.device)
        self.tokenizer = tokenizer
        names = [self.model.config.id2label[i] for i in range(3)]
        self.order = [names.index("entailment"), names.index("neutral"), names.index("contradiction")]

    def __call__(self, pairs, progress=None):  # noqa: ARG002 (same signature as NumpyScorer)
        lengths = [self.tokenizer.count(e) + self.tokenizer.count(c) for e, c in pairs]
        order = np.argsort(lengths)[::-1]
        out = np.zeros((len(pairs), 3), dtype=np.float32)
        for batch in batches(order, lengths, 8192):
            ids, _ = self.tokenizer.batch([pairs[i] for i in batch])
            ids = self.torch.from_numpy(ids).to(self.device)
            with self.torch.no_grad():
                logits = self.model(input_ids=ids, attention_mask=(ids != self.tokenizer.pad_id).long()).logits
            out[batch] = self.torch.softmax(logits, -1).cpu().numpy()[:, self.order]
        return out


def make_scorer(repo, tokenizer, engine):
    if engine == "torch":
        try:
            return TorchScorer(repo, tokenizer)
        except ImportError:
            print("PyTorch not installed, using the NumPy engine (slower).")
    return NumpyScorer(load_model(repo), tokenizer)


def score_items(items, repo, window, tag, engine="torch"):
    """Per response: list of (windows, 3) probability arrays, one per claim. Cached on disk."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{repo.split('/')[-1]}_w{window}_k{TOP_WINDOWS}_{tag}_{engine}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        return {k: [np.array(p) for p in v] for k, v in cached.items()}
    tok = load_tokenizer(repo)
    checker = Checker(make_scorer(repo, tok, engine),
                      {"window_sentences": window, "top_windows": TOP_WINDOWS,
                       "support_threshold": 0.5, "contradiction_threshold": 0.5})
    out, t0 = {}, time.time()
    for n, item in enumerate(items, 1):
        report = checker.check(item["source"], "\n".join(s.text for s, _ in item["sentences"]))
        assert len(report.claims) == len(item["sentences"]), item["id"]
        out[item["id"]] = [c.probs for c in report.claims]
        if n % 100 == 0:
            print(f"  {tag} {repo.split('/')[-1]} window {window}: {n}/{len(items)} ({time.time() - t0:.0f}s)")
    path.write_text(json.dumps({k: [p.tolist() for p in v] for k, v in out.items()}))
    return out


# ---------------------------------------------------------------- metrics


def auroc(scores, positives):
    """Probability that a random positive scores above a random negative (ties count half)."""
    scores, positives = np.asarray(scores, float), np.asarray(positives, bool)
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    s = scores[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = positives.sum(), (~positives).sum()
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def flag_metrics(flagged, positives):
    flagged, positives = np.asarray(flagged, bool), np.asarray(positives, bool)
    tp = (flagged & positives).sum()
    precision = tp / max(flagged.sum(), 1)
    recall = tp / max(positives.sum(), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    tnr = (~flagged & ~positives).sum() / max((~positives).sum(), 1)
    return {"precision": round(float(precision), 4), "recall": round(float(recall), 4),
            "f1": round(float(f1), 4), "balanced_accuracy": round(float((recall + tnr) / 2), 4),
            "flagged_share": round(float(flagged.mean()), 4)}


def best_threshold(scores, positives, lower_is_positive=True):
    """Threshold maximising F1 of the positive class. Positive = score below threshold."""
    best = (0, 0.5)
    for t in np.unique(np.round(scores, 3)):
        flagged = scores < t if lower_is_positive else scores >= t
        f1 = flag_metrics(flagged, positives)["f1"]
        if f1 > best[0]:
            best = (f1, float(t))
    return best[1]


def collect(items, probs):
    """Flatten to per-sentence arrays: support, contradiction, overlap baseline, label, response, model."""
    rows = defaultdict(list)
    for item in items:
        source_words = set(content_words(item["source"]))
        for (span, label), p in zip(item["sentences"], probs[item["id"]]):
            rows["support"].append(p[:, 0].max())
            rows["contradiction"].append(p[:, 2].max())
            rows["overlap"].append(overlap_support(span.text, source_words))
            rows["label"].append(label)
            rows["response"].append(item["id"])
            rows["model"].append(item["model"])
    return {k: np.array(v) for k, v in rows.items()}


# ---------------------------------------------------------------- tuning


def tune(candidates=CANDIDATES):
    print("Tuning on a dev sample of RAGTruth's train split (no test data is used).")
    dev = {task: data.dev_sample(task, n_sources=DEV_SOURCES) for task in TASKS}
    table = []

    def trial(repo, window):
        aucs = {}
        for task in TASKS:
            rows = collect(dev[task], score_items(dev[task], repo, window, f"dev-{task}"))
            aucs[task] = round(auroc(-rows["support"], rows["label"] != SUPPORTED), 4)
        table.append({"model": repo, "window_sentences": window, "dev_auroc": aucs,
                      "mean": round(float(np.mean(list(aucs.values()))), 4)})
        print(" ", table[-1])

    # Both models with 3-sentence windows, then the better one with 2 and 4.
    for repo in candidates:
        trial(repo, 3)
    winner = max(table, key=lambda r: r["mean"])["model"]
    for window in (2, 4):
        trial(winner, window)
    best = max(table, key=lambda r: r["mean"])

    repo, window = best["model"], best["window_sentences"]
    rows = [collect(dev[t], score_items(dev[t], repo, window, f"dev-{t}")) for t in TASKS]
    rows = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    flagged_true = rows["label"] != SUPPORTED
    t_support = best_threshold(rows["support"], flagged_true)
    t_overlap = best_threshold(rows["overlap"], flagged_true)
    # Among sentences the checker flags, split contradicted / not mentioned.
    sel = rows["support"] < t_support
    # Only truly hallucinated sentences count here. Balanced accuracy is nearly flat across
    # thresholds, so take the most conservative one (fewest "contradicted" calls) within
    # 0.02 of the best: calling a sentence contradicted is the stronger accusation.
    sub_true = rows["label"][sel] == CONTRADICTED
    hallucinated = rows["label"][sel] != SUPPORTED
    split = {}
    for t in np.round(np.arange(0.05, 1.0, 0.05), 2):
        pred = rows["contradiction"][sel] >= t
        tpr = (pred & sub_true).sum() / max(sub_true.sum(), 1)
        tnr = (~pred & ~sub_true & hallucinated).sum() / max((~sub_true & hallucinated).sum(), 1)
        split[float(t)] = round(float((tpr + tnr) / 2), 4)
    best_c = max(split.values())
    t_contra = max(t for t, b in split.items() if b >= best_c - 0.02)
    settings = {"model": repo, "window_sentences": window, "top_windows": TOP_WINDOWS,
                "support_threshold": round(t_support, 3), "contradiction_threshold": t_contra}
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps({
        "checker": settings, "overlap_baseline_threshold": round(t_overlap, 3),
        "dev_split_balanced_accuracy": split,
        "dev_split_auroc": round(auroc(rows["contradiction"][sel][hallucinated], sub_true[hallucinated]), 4),
        "dev": {"sources_per_task": DEV_SOURCES, "responses": {t: len(dev[t]) for t in TASKS},
                "sentences": int(len(rows["label"])), "labels": dict(Counter(rows["label"].tolist())),
                "candidates": table},
    }, indent=2))
    print("Saved", SETTINGS_PATH, settings)


# ---------------------------------------------------------------- test


def evaluate(numpy_check=12, model=None):
    saved = json.loads(SETTINGS_PATH.read_text())
    if model and saved["checker"]["model"] != model:
        raise SystemExit(f"results/settings.json was tuned for {saved['checker']['model']}; "
                         f"run: python evaluate.py --tune --model {model}")
    st, t_overlap = saved["checker"], saved["overlap_baseline_threshold"]
    repo, window = st["model"], st["window_sentences"]
    results = {"settings": st, "overlap_baseline_threshold": t_overlap, "tasks": {}}
    for task in TASKS:
        items = data.load(task, "test")
        probs = score_items(items, repo, window, f"test-{task}")
        rows = collect(items, probs)
        positives = rows["label"] != SUPPORTED
        flagged = rows["support"] < st["support_threshold"]
        res = {
            "responses": len(items), "sentences": int(len(positives)),
            "labels": dict(Counter(rows["label"].tolist())),
            "auroc": {"checker": round(auroc(-rows["support"], positives), 4),
                      "overlap": round(auroc(-rows["overlap"], positives), 4)},
            "sentence": {"checker": flag_metrics(flagged, positives),
                         "overlap": flag_metrics(rows["overlap"] < t_overlap, positives),
                         "flag_everything": flag_metrics(np.ones_like(positives), positives)},
        }
        # Response level: a response is hallucinated if any sentence is.
        resp_true, resp_pred, resp_ovl = defaultdict(bool), defaultdict(bool), defaultdict(bool)
        for r, pos, f, o in zip(rows["response"], positives, flagged, rows["overlap"] < t_overlap):
            resp_true[r] |= bool(pos)
            resp_pred[r] |= bool(f)
            resp_ovl[r] |= bool(o)
        keys = sorted(resp_true)
        res["response"] = {
            "checker": flag_metrics([resp_pred[k] for k in keys], [resp_true[k] for k in keys]),
            "overlap": flag_metrics([resp_ovl[k] for k in keys], [resp_true[k] for k in keys]),
            "hallucinated_share": round(float(np.mean([resp_true[k] for k in keys])), 4)}
        # Three-way verdicts against the three labels.
        verdict = np.where(~flagged, SUPPORTED,
                           np.where(rows["contradiction"] >= st["contradiction_threshold"],
                                    CONTRADICTED, NOT_MENTIONED))
        labels = [SUPPORTED, CONTRADICTED, NOT_MENTIONED]
        res["confusion"] = {"rows_true_cols_predicted": labels,
                            "matrix": [[int(((rows["label"] == a) & (verdict == b)).sum())
                                        for b in labels] for a in labels]}
        res["by_llm"] = {}
        for m in sorted(set(rows["model"])):
            sel = rows["model"] == m
            res["by_llm"][m] = {"sentences": int(sel.sum()),
                                "hallucinated": int(positives[sel].sum()),
                                "recall": flag_metrics(flagged[sel], positives[sel])["recall"],
                                "precision": flag_metrics(flagged[sel], positives[sel])["precision"]}
        results["tasks"][task] = res
        print(task, json.dumps({k: res[k] for k in ("auroc", "sentence", "response")}, indent=1))

    if numpy_check:
        results["numpy_check"] = numpy_agreement(repo, window, numpy_check)
        print("NumPy vs PyTorch:", results["numpy_check"])
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print("Saved", RESULTS_PATH)


def numpy_agreement(repo, window, n):
    """Re-score a few test responses with the NumPy engine and compare."""
    items = random.Random(1).sample(data.load("Summary", "test"), n)
    a = score_items(items, repo, window, f"numpycheck{n}", engine="torch")
    b = score_items(items, repo, window, f"numpycheck{n}", engine="numpy")
    diffs = [np.abs(x - y).max() for k in a for x, y in zip(a[k], b[k])]
    return {"responses": n, "claims": len(diffs), "max_abs_prob_diff": float(max(diffs))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--model", help="tune/evaluate only this model: a Hugging Face id, or a folder in models/")
    args = ap.parse_args()
    data.download()
    candidates = [args.model] if args.model else CANDIDATES
    for repo in candidates:
        if not is_downloaded(repo):
            download(repo)
    tune(candidates) if args.tune else evaluate(model=args.model)
