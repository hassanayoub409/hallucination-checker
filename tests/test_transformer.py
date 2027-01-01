import json
import math
import struct

import numpy as np

from hallucination_checker.transformer import (create_look_ahead_mask, create_padding_mask, gelu,
                                               get_angles, layer_norm, positional_encoding,
                                               scaled_dot_product_attention, softmax)
from hallucination_checker.weights import load_safetensors


def test_positional_encoding_matches_formula():
    pe = positional_encoding(50, 16)
    assert pe.shape == (1, 50, 16)
    pos, i = 7, 3
    assert np.isclose(pe[0, pos, 2 * i], math.sin(pos / 10000 ** (2 * i / 16)), atol=1e-6)
    assert np.isclose(pe[0, pos, 2 * i + 1], math.cos(pos / 10000 ** (2 * i / 16)), atol=1e-6)
    angles = get_angles(np.arange(4)[:, None], np.arange(8)[None, :], 8)
    assert np.allclose(angles[:, 0], angles[:, 1])   # paired dimensions share a frequency


def test_masks():
    m = create_padding_mask(np.array([[7, 6, 0, 0, 1]]))
    assert m.shape == (1, 1, 5) and m.tolist() == [[[1, 1, 0, 0, 1]]]
    la = create_look_ahead_mask(3)[0]
    assert la.tolist() == [[1, 0, 0], [1, 1, 0], [1, 1, 1]]


def test_scaled_dot_product_attention():
    rng = np.random.default_rng(0)
    q, k, v = rng.normal(size=(2, 4, 8)), rng.normal(size=(2, 5, 8)), rng.normal(size=(2, 5, 3))
    mask = np.array([1, 1, 1, 0, 0], dtype=np.float32)[None, None, :]
    out, w = scaled_dot_product_attention(q, k, v, mask)
    expected_w = softmax(q @ k.transpose(0, 2, 1) / np.sqrt(8) + (1 - mask) * -1e9)
    assert np.allclose(w, expected_w)
    assert np.allclose(w.sum(-1), 1) and np.allclose(w[..., 3:], 0)
    assert np.allclose(out, w @ v)


def test_layer_norm_and_gelu():
    x = np.array([[1.0, 2.0, 3.0, 6.0]])
    y = layer_norm(x, np.ones(4), np.zeros(4), 1e-12)
    assert np.isclose(y.mean(), 0) and np.isclose(y.std(), 1, atol=1e-6)
    xs = np.linspace(-5, 5, 101)
    exact = np.array([0.5 * t * (1 + math.erf(t / math.sqrt(2))) for t in xs])
    assert np.abs(gelu(xs) - exact).max() < 1e-6


def test_safetensors_reader(tmp_path):
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.array([1, 2], dtype=np.int64)
    header = {"a": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
              "b": {"dtype": "I64", "shape": [2], "data_offsets": [24, 40]},
              "__metadata__": {"format": "pt"}}
    raw = json.dumps(header).encode()
    path = tmp_path / "t.safetensors"
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + a.tobytes() + b.tobytes())
    t = load_safetensors(path)
    assert np.array_equal(t["a"], a) and np.array_equal(t["b"], b) and "__metadata__" not in t
