# models/

The app downloads its model here on first run:
[`cross-encoder/nli-distilroberta-base`](https://huggingface.co/cross-encoder/nli-distilroberta-base)
(Apache-2.0, about 330 MB). Only `config.json`, `model.safetensors` and `tokenizer.json` are needed.

`evaluate.py --tune` also downloads the second candidate,
[`cross-encoder/nli-MiniLM2-L6-H768`](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768).

A model fine-tuned with `notebooks/colab.ipynb` goes in its own folder here, e.g. `models/nli-ragtruth/`.

Weights are not committed: each file is over GitHub's 100 MB limit.
