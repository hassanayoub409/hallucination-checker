"""RAGTruth: LLM responses with human-annotated hallucination spans.

Every response sentence gets a label from the spans that overlap it:
  contradicted   overlaps an "Evident/Subtle Conflict" span
  not mentioned  overlaps only "Evident/Subtle Baseless Info" spans
  supported      overlaps no span
"""

import json
import random
import urllib.request

from .paths import DATA_DIR
from .text import is_claim, split_sentences

RAW = DATA_DIR / "raw"
URL = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/{}"
FILES = ("response.jsonl", "source_info.jsonl")


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if not (RAW / name).exists():
            urllib.request.urlretrieve(URL.format(name), RAW / name)


def source_text(info):
    """The text the LLM was given. QA: the passages (the question is not evidence)."""
    task, s = info["task_type"], info["source_info"]
    if task == "Summary":
        return s
    if task == "QA":
        return s["passages"]
    return json.dumps(s, ensure_ascii=False, indent=1)


def load(task="Summary", split="test"):
    """[{id, model, source, response, sentences: [(Span, label)]}] for one task and split."""
    sources = {}
    for line in open(RAW / "source_info.jsonl"):
        info = json.loads(line)
        sources[info["source_id"]] = info
    items = []
    for line in open(RAW / "response.jsonl"):
        r = json.loads(line)
        info = sources[r["source_id"]]
        if info["task_type"] != task or r["split"] != split:
            continue
        sentences = []
        for s in split_sentences(r["response"]):
            if is_claim(s.text):
                sentences.append((s, label_sentence(s, r["labels"])))
        items.append({"id": r["id"], "source_id": r["source_id"], "model": r["model"],
                      "source": source_text(info), "response": r["response"],
                      "sentences": sentences})
    return items


def label_sentence(span, labels):
    kinds = [l["label_type"] for l in labels if l["start"] < span.end and l["end"] > span.start]
    if any("Conflict" in k for k in kinds):
        return "contradicted"
    if kinds:
        return "not mentioned"
    return "supported"


def dev_sample(task, n_sources=40, seed=0):
    """Responses for tuning, from the training split: n_sources sources, all their responses."""
    items = load(task, "train")
    ids = sorted({x["source_id"] for x in items})
    keep = set(random.Random(seed).sample(ids, min(n_sources, len(ids))))
    return [x for x in items if x["source_id"] in keep]
