"""The NumPy Transformer gives the same probabilities as Hugging Face's PyTorch model.

Needs the downloaded checkpoint plus torch and transformers (requirements-dev.txt); skipped otherwise.
"""

import numpy as np
import pytest

from hallucination_checker import weights
from hallucination_checker.transformer import Trace
from hallucination_checker.walkthrough import Walkthrough

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

REPO = weights.MODEL_REPO
PAIRS = [
    ("Revenue rose 12% in 2021 to $4.2 billion, the company said on Tuesday.", "Revenue fell in 2021."),
    ("Anne Frank died of typhus in Bergen-Belsen in early 1945.", "Anne Frank died in 1945."),
    ("A man is playing a guitar on stage.", "The man sings a song about the ocean."),
]


@pytest.fixture(scope="module")
def models():
    if not weights.is_downloaded(REPO):
        pytest.skip("model not downloaded")
    ref = transformers.AutoModelForSequenceClassification.from_pretrained(weights.model_dir(REPO)).eval()
    return weights.load_model(REPO), weights.load_tokenizer(REPO), ref


def test_logits_match_pytorch(models):
    ours, tok, ref = models
    ids, _ = tok.batch(PAIRS)
    hf_tok = transformers.AutoTokenizer.from_pretrained(weights.model_dir(REPO))
    hf = hf_tok([e for e, _ in PAIRS], [c for _, c in PAIRS], padding=True, return_tensors="np")
    assert np.array_equal(hf["input_ids"], ids)     # same tokens, same pair format
    with torch.no_grad():
        expected = ref(input_ids=torch.from_numpy(ids),
                       attention_mask=torch.from_numpy((ids != tok.pad_id).astype(np.int64))).logits.numpy()
    assert np.abs(ours(ids) - expected).max() < 1e-4


def test_traced_attention_matches_pytorch(models):
    ours, tok, ref = models
    walk = Walkthrough.run(ours, tok, *PAIRS[0])
    ids = torch.tensor([walk.encoded.ids])
    with torch.no_grad():
        out = ref(input_ids=ids, output_attentions=True, output_hidden_states=True)
    for l in range(walk.n_layers):
        assert np.abs(walk.trace.layers[l]["attention"] - out.attentions[l][0].numpy()).max() < 1e-4
        assert np.abs(walk.trace.layers[l]["output"] - out.hidden_states[l + 1][0].numpy()).max() < 1e-3
    assert np.abs(walk.trace.embedded - out.hidden_states[0][0].numpy()).max() < 1e-4
    assert np.allclose(walk.early_readout()[-1], walk.trace.probs, atol=1e-5)


def test_trace_does_not_change_the_result(models):
    ours, tok, _ = models
    ids, _ = tok.batch(PAIRS[:1])
    assert np.allclose(ours(ids, Trace()), ours(ids))
