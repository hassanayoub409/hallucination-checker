"""Pick the app's examples from RAGTruth's test split -> assets/examples.json.

Selection uses only length and the human labels (never the model's output):
short sources (one chunk), and at least one contradicted or not-mentioned sentence.
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hallucination_checker import data  # noqa: E402
from hallucination_checker.paths import ASSETS_DIR  # noqa: E402
from hallucination_checker.weights import load_tokenizer  # noqa: E402

PER_TASK = {"Summary": 4, "QA": 3}


def notes(response_id, labels_by_id, span):
    out = []
    for l in labels_by_id[response_id]:
        if l["start"] < span.end and l["end"] > span.start:
            lines = [x.strip() for x in l["meta"].split("\n")[1:] if x.strip()]
            out.append(" ".join(lines))
    return " | ".join(out)


def main():
    tok = load_tokenizer()
    labels_by_id = {}
    for line in open(data.RAW / "response.jsonl"):
        r = json.loads(line)
        labels_by_id[r["id"]] = r["labels"]
    examples = []
    for task, n in PER_TASK.items():
        items = [x for x in data.load(task, "test")
                 if 120 <= tok.count(x["source"]) <= 380
                 and any(l != "supported" for _, l in x["sentences"])
                 and any(l == "supported" for _, l in x["sentences"])
                 and len(x["sentences"]) <= 8]
        random.Random(7).shuffle(items)
        seen_models, seen_sources = set(), set()
        for x in items:
            if x["model"] in seen_models or x["source_id"] in seen_sources:
                continue
            seen_models.add(x["model"])
            seen_sources.add(x["source_id"])
            kind = "News summary" if task == "Summary" else "Answer from retrieved passages"
            first = x["source"].split()[:7] if task == "Summary" else x["response"].split()[:7]
            examples.append({
                "title": f"{kind}, by {x['model']}: {' '.join(first)}...",
                "task": task, "model": x["model"], "ragtruth_id": x["id"],
                "source": x["source"], "response": x["response"],
                "sentences": [{"text": s.text, "label": l, "note": notes(x["id"], labels_by_id, s)}
                              for s, l in x["sentences"]],
            })
            if len(seen_models) == n:
                break
    ASSETS_DIR.mkdir(exist_ok=True)
    (ASSETS_DIR / "examples.json").write_text(json.dumps(examples, indent=1, ensure_ascii=False))
    for e in examples:
        print(e["title"], [s["label"] for s in e["sentences"]])


if __name__ == "__main__":
    main()
