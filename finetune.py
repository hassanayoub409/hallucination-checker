"""Optional: fine-tune the NLI model on RAGTruth's training split (GPU recommended; see notebooks/colab.ipynb).

The app works without this. It is the natural next step: the public checkpoint was
trained on MNLI/SNLI sentence pairs, not on LLM output.

Training pairs mirror how the checker uses the model. For every claim sentence of a
training response, the checker retrieves source windows and the base model scores
them; the training premise is the window the label points to:

    supported      -> the window with the highest entailment,   label entailment
    contradicted   -> the window with the highest contradiction, label contradiction
    not mentioned  -> the top retrieved window,                  label neutral

Sources in the dev sample used by `evaluate.py --tune` are left out, so tuning and the
test split stay unseen.

    python finetune.py                    # -> models/nli-ragtruth/
    python evaluate.py --tune --model nli-ragtruth
    python evaluate.py --model nli-ragtruth
"""

import argparse
import json
import random
import shutil

import numpy as np

from hallucination_checker import data
from hallucination_checker.checker import Checker
from hallucination_checker.paths import MODELS_DIR
from hallucination_checker.weights import MODEL_REPO, download, is_downloaded, load_tokenizer, model_dir

LABEL_OF = {"supported": "entailment", "contradicted": "contradiction", "not mentioned": "neutral"}


def build_pairs(scorer, settings, limit=None):
    dev_sources = {x["source_id"] for t in ("Summary", "QA") for x in data.dev_sample(t, n_sources=50)}
    items = [x for t in ("Summary", "QA") for x in data.load(t, "train") if x["source_id"] not in dev_sources]
    random.Random(0).shuffle(items)
    items = items[:limit] if limit else items
    checker = Checker(scorer, settings)
    pairs = []
    for n, item in enumerate(items, 1):
        report = checker.check(item["source"], "\n".join(s.text for s, _ in item["sentences"]))
        for claim, (_, label) in zip(report.claims, item["sentences"]):
            if label == "supported":
                k = int(claim.probs[:, 0].argmax())
            elif label == "contradicted":
                k = int(claim.probs[:, 2].argmax())
            else:
                k = 0
            pairs.append((report.window_text(claim.windows[k]), claim.text, LABEL_OF[label]))
        if n % 500 == 0:
            print(f"  built pairs for {n}/{len(items)} responses")
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=MODEL_REPO)
    ap.add_argument("--out", default="nli-ragtruth")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--supported-ratio", type=float, default=3.0,
                    help="keep at most this many supported pairs per flagged pair")
    ap.add_argument("--limit", type=int, help="use only this many responses (smoke test)")
    ap.add_argument("--max-steps", type=int, help="stop after this many steps (smoke test)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification

    from evaluate import TorchScorer

    data.download()
    if not is_downloaded(args.base):
        download(args.base)
    settings_path = MODELS_DIR.parent / "results" / "settings.json"
    settings = json.loads(settings_path.read_text())["checker"] if settings_path.exists() else {}
    settings = {"window_sentences": settings.get("window_sentences", 3), "top_windows": 8,
                "support_threshold": 0.5, "contradiction_threshold": 0.5}

    tok = load_tokenizer(args.base)
    print("Building training pairs with the base model...")
    pairs = build_pairs(TorchScorer(args.base, tok), settings, args.limit)
    flagged = [p for p in pairs if p[2] != "entailment"]
    supported = [p for p in pairs if p[2] == "entailment"]
    random.Random(1).shuffle(supported)
    keep = max(int(args.supported_ratio * len(flagged)), 1)
    pairs = flagged + supported[:keep]
    random.Random(2).shuffle(pairs)
    print(f"{len(pairs)} pairs: {len(flagged)} flagged, {min(keep, len(supported))} supported")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(model_dir(args.base)).to(device)
    label_id = model.config.label2id
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * ((len(pairs) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.06 * total)) * max(0.0, 1 - s / total))
    model.train()
    step = 0
    for epoch in range(args.epochs):
        losses = []
        for b in range(0, len(pairs), args.batch):
            chunk = pairs[b:b + args.batch]
            ids, _ = tok.batch([(e, c) for e, c, _ in chunk])
            ids = torch.from_numpy(ids).to(device)
            labels = torch.tensor([label_id[l] for _, _, l in chunk], device=device)
            out = model(input_ids=ids, attention_mask=(ids != tok.pad_id).long(), labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(out.loss.item())
            step += 1
            if step % 100 == 0:
                print(f"  epoch {epoch + 1} step {step}/{total} loss {np.mean(losses[-100:]):.4f}")
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break

    out_dir = MODELS_DIR / args.out
    model.cpu().save_pretrained(out_dir, safe_serialization=True)
    shutil.copy(model_dir(args.base) / "tokenizer.json", out_dir / "tokenizer.json")
    print("Saved", out_dir)


if __name__ == "__main__":
    main()
