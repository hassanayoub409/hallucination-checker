# Hallucination Checker

**Is every sentence of this AI summary actually in the source? And how does a Transformer decide?**

Chatbots summarise articles, answer from retrieved documents and draft reports, and some of what they write is not in the source: a wrong number, an invented detail, a confident "no one was hurt" that the article never said. Reading the source again to verify every sentence is slow, and that is the step people skip.

**Hallucination Checker** is a desktop app that checks an AI-written text against its source, sentence by sentence. Each sentence is marked *supported*, *contradicted* or *not mentioned*, with the passage of the source it was compared with highlighted. The second half of the app is a walkthrough: pick any sentence and follow it through the Transformer that judged it, stage by stage, from tokens to the verdict, with the real numbers of that forward pass.

The Transformer runs on **NumPy, on your computer**. Its building blocks are the functions from the Transformer lab of DeepLearning.AI's Sequence Models course (`scaled_dot_product_attention`, `EncoderLayer`, `positional_encoding`, the masks), loaded with the weights of a public pretrained model. A test shows the result matches Hugging Face's PyTorch implementation to 1e-6.

![Checking an AI summary against its source](assets/screenshots/check.png)

## How well does it work?

Measured on the **held-out test split of [RAGTruth](https://github.com/ParticleMedia/RAGTruth)**, a corpus of real LLM output (GPT-3.5, GPT-4, Llama-2 7B/13B/70B, Mistral-7B) in which human annotators marked every hallucinated span. The checker's settings (model, passage size, both thresholds) were chosen on a sample of the *training* split, so the test split was never looked at before this run. Every number below is in [`results/results.json`](results/results.json).

The task is hard because hallucinations are rare: only 5.5% of summary sentences and 6.9% of answer sentences are hallucinated. The baseline is a keyword-overlap score (the share of a sentence's content words that appear in the source), tuned on the same data.

| Test split, sentence level | News summaries (CNN/DM) | Answers from web passages (MS MARCO) |
|---|---|---|
| Sentences (hallucinated) | 4,706 (259) | 4,949 (339) |
| **AUROC, checker** | **0.731** | 0.793 |
| AUROC, keyword overlap | 0.707 | **0.811** |
| Recall of hallucinated sentences, checker | 59% | 57% |
| Precision of the flags, checker | 11% | 18% |
| Share of sentences flagged, checker | 28% | 21% |

What that means in practice:

- **As a triage tool it helps.** Reading only the 28% of summary sentences the checker flags finds 59% of the hallucinated ones. At the response level it flags 87% of the summaries and answers that contain a hallucination.
- **It is not a judge.** Most flags are false alarms (precision 11 to 18%), so a flag means "check this sentence", not "this is wrong".
- **The Transformer beats keyword matching on summaries, not on answers.** Summaries paraphrase, and the NLI model handles paraphrase better than word overlap. The QA answers copy phrases from the passages, and their typical hallucination is an added detail with new words, which word overlap catches just as well. I report this as it came out.
- **Telling "contradicted" from "not mentioned" is weak.** Of the 110 truly contradicted summary sentences, only 21 were labelled contradicted. Take the type as a hint and the flag as the signal.
- **Stronger LLMs hallucinate less, and their slips are harder to catch.** The checker finds 25% of GPT-4's few hallucinated summary sentences and 67% of Mistral-7B's.
- **The NumPy engine gives the same answers as PyTorch.** Across 53 claims the largest difference in any probability was 2e-6.

## Using the app

**1. Check a text.** Paste a source and an AI-written text, or pick one of seven examples from RAGTruth's test split (four news summaries, three answers, written by six different LLMs). Press *Check claims*.

![Input view](assets/screenshots/input.png)

**2. Read the verdicts.** Each sentence gets a colour: green *supported*, amber *not mentioned*, red *contradicted*. Select one to see its entailment, neutral and contradiction scores and the passage of the source it was compared with, highlighted in the full source. For the examples, the human annotators' label is shown next to the checker's, including where they disagree. The screenshot at the top shows this view.

**3. Go inside the Transformer.** *Inside the Transformer* takes the selected sentence and the passage that decided its verdict, and walks through the forward pass in eight stages. Every number on these pages comes from that one pass. The bar at the top switches to another sentence, or to any other passage retrieved for it.

| | |
|---|---|
| ![Tokens](assets/screenshots/tokens.png) | ![Embeddings](assets/screenshots/embeddings.png) |
| **Tokens.** The passage and the claim become one sequence, `<s> passage </s></s> claim </s>`, split into byte-pair pieces. A switch shows the token ids the model actually receives. | **Embeddings.** Each token id looks up a 768-number vector. The page shows those vectors and the vocabulary tokens nearest to each one. |
| ![Positions](assets/screenshots/positions.png) | ![Self-attention](assets/screenshots/attention.png) |
| **Positions.** Attention by itself ignores word order. The lab's sinusoidal `positional_encoding` is shown next to the learned position vectors this model uses, with how similar each position is to the others. | **Self-attention.** One head of `scaled_dot_product_attention`, step by step for a chosen word: scores, scaling, softmax, weighted sum. The encoder's padding mask can be compared with the decoder's look-ahead mask from the lab. |
| ![Multi-head attention](assets/screenshots/heads.png) | ![Encoder layer](assets/screenshots/layer.png) |
| **Multi-head attention.** All 12 heads of a layer at once, a map of how much each head looks across from the claim to the passage, and the strongest links. Here layer 4, head 10 links "militants" in the claim to "terrorists" in the source. Click a head to open it. | **Encoder layer.** Attention, add and LayerNorm, feed-forward, add and LayerNorm: the lab's `EncoderLayer`, with how much each step changes the vectors. |
| ![Six layers](assets/screenshots/stack.png) | ![Verdict](assets/screenshots/verdict.png) |
| **Six layers.** The classification head applied after every layer shows when the model makes up its mind; for this claim it only becomes decisive in layers 5 and 6. | **Verdict.** The head turns the final `<s>` vector into three scores. The claim is scored against every retrieved passage, and the tuned rule turns the best scores into the verdict. |

## Get it running

```bash
git clone https://github.com/hassanayoub409/hallucination-checker.git
cd hallucination-checker
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

On first start the app asks to download the model, [`cross-encoder/nli-distilroberta-base`](https://huggingface.co/cross-encoder/nli-distilroberta-base) (Apache-2.0, about 330 MB), into `models/`. No training is needed. The tuned settings it uses are in `results/settings.json`. Requires Python 3.9 to 3.12. PyQt6 is pinned below 6.9 because 6.9 has no wheels for older Intel Macs.

### Reproduce the results

```bash
pip install -r requirements-dev.txt      # adds PyTorch, transformers, pytest
python evaluate.py --tune                # model, window size, thresholds on RAGTruth's TRAIN split
python evaluate.py                       # held-out TEST split -> results/results.json
python -m pytest                         # 15 tests, including NumPy vs PyTorch parity
QT_QPA_PLATFORM=offscreen python scripts/screenshots.py 0   # README screenshots
```

`evaluate.py` downloads RAGTruth (36 MB) itself and scores with PyTorch, which is about 5x faster than NumPy on a CPU. On a 2014 laptop the tuning takes about 2.5 hours and the test run about 1.6 hours; `notebooks/colab.ipynb` runs both on a free GPU in minutes.

**Going further (optional, not needed for the app):** `finetune.py` fine-tunes the model on RAGTruth's training split, leaving the tuning and test data out. The Colab notebook runs it, tunes and tests the result, and downloads a zip; unzip it into the project and the app uses the fine-tuned model automatically. This has not been run for the numbers above.

## How it works

```
source ──> sentences ──> overlapping passages of 3 sentences
                                   │
AI text ──> sentences (claims) ────┼──> retrieve the 8 passages sharing the rarest words with the claim
                                   │
                                   └──> NLI Transformer scores each (passage, claim) pair:
                                        entailment / neutral / contradiction
                                   │
                                   └──> supported      if best entailment     >= 0.126
                                        contradicted   else if best contradiction >= 0.55
                                        not mentioned  otherwise
```

- **The model** is a cross-encoder trained for natural language inference (NLI): given a premise and a hypothesis, it says whether the premise entails, contradicts or says nothing about the hypothesis. Here the premise is a passage of the source and the hypothesis is one sentence of the AI text.
- **Why passages and not the whole source.** NLI models are trained on short premises. Given a whole article, the entailment score collapsed to almost zero even for sentences copied from it. Passages of three sentences keep the premise in the range the model knows, and three beat two and four on the tuning data.
- **Thresholds.** The support threshold maximises F1 for "flag this sentence" on the tuning data. It is low (0.126) because the model is cautious on long, real-world premises. The contradiction threshold is the most conservative one within 0.02 of the best balanced accuracy for telling contradicted from not mentioned. `evaluate.py --tune` also compared a second public checkpoint (`nli-MiniLM2-L6-H768`); DistilRoBERTa scored slightly higher.
- **The Transformer is written in NumPy** in the shape of the course lab, with the lab's function names, and loads the checkpoint's weights from its safetensors file with a NumPy-only reader. A pretrained model differs from the lab's encoder in four places, each documented in [`transformer.py`](hallucination_checker/transformer.py): learned position vectors instead of sinusoids, a LayerNorm on the embeddings with no sqrt(d) scaling, GELU instead of ReLU in the feed-forward block, and a classification head on top. `tests/test_parity.py` checks every layer's attention and hidden states against Hugging Face's implementation.

## Limitations

- **Precision is low** (see the results). The checker points at sentences worth checking; it cannot replace reading them.
- **The model never saw LLM output in training.** It learned NLI from MNLI and SNLI, sentence pairs written by crowd workers. `finetune.py` is the obvious next step but has not been run for this release.
- **Only what the source says counts.** A sentence that is true but missing from the source is marked *not mentioned*, which is the intended behaviour for checking summaries and retrieval-based answers, not fact-checking against the world.
- **A claim is checked against passages of three consecutive sentences,** so a claim that combines facts from distant parts of the source can be missed or flagged wrongly. Very long sources are slow on a CPU: every claim is scored against eight passages.
- **English only,** and sentence splitting is rule-based.
- **The examples show failures as well as successes.** On the Golan Heights example every verdict matches the annotators. Others show a false contradiction, missed hallucinations, and a hallucination found but given the wrong type. They were picked from the test split without looking at the model's output, and kept as they came.

## Project structure

```
app.py                          # starts the desktop app
hallucination_checker/
  transformer.py                # the lab's functions in NumPy: positional_encoding, masks,
                                #   scaled_dot_product_attention, MultiHeadAttention, EncoderLayer,
                                #   Encoder, plus the classification head; records a trace
  weights.py                    # safetensors reader (NumPy only), model download
  tokenizer.py                  # (evidence, claim) pair encoding, readable BPE pieces
  text.py                       # sentence splitting with offsets, windows
  checker.py                    # retrieve passages, score with NLI, decide the verdict
  walkthrough.py                # everything the stage pages show, computed from a trace
  baselines.py                  # keyword-overlap baseline
  data.py                       # RAGTruth loading and sentence labels
  app/                          # PyQt6 interface: window, pages, painted widgets, theme
evaluate.py                     # tuning and test evaluation
finetune.py                     # optional fine-tuning on RAGTruth
scripts/                        # app examples, screenshots
notebooks/colab.ipynb           # optional GPU run of evaluate.py and finetune.py
results/                        # settings.json (tuned), results.json (test results)
assets/                         # examples.json, screenshots
tests/                          # python -m pytest
```

## Acknowledgements and data

- **Course.** This project grew out of the Transformer programming assignments of the [Sequence Models](https://www.coursera.org/learn/nlp-sequence-models) course in the [Deep Learning Specialization](https://www.coursera.org/specializations/deep-learning) by **DeepLearning.AI** on **Coursera**, taught by Andrew Ng, Kian Katanforoosh and Younes Bensouda Mourri. The Transformer functions follow the structure of the exercises I completed in that course. All rights to the course materials remain with DeepLearning.AI and Coursera. No course notebooks, datasets, images or other materials are included in this repository, and this project is not affiliated with or endorsed by DeepLearning.AI or Coursera.
- **Model.** [`cross-encoder/nli-distilroberta-base`](https://huggingface.co/cross-encoder/nli-distilroberta-base) by the Sentence-Transformers team, Apache-2.0, trained on SNLI and MultiNLI from [DistilRoBERTa](https://huggingface.co/distilroberta-base). It is downloaded on first use and not redistributed here.
- **Data.** RAGTruth, MIT licence: Niu et al., *RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models*, ACL 2024. Its source texts come from CNN/Daily Mail and MS MARCO. `evaluate.py` downloads it; `assets/examples.json` contains seven items from its test split.
- **Architecture.** Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.

## License

The code in this repository is released under the [MIT License](LICENSE). The model, the dataset and the course materials keep their own licences and rights, as listed above.
