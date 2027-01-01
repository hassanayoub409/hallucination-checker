"""A Transformer encoder in NumPy, written in the shape of the Transformer lab.

The functions keep the lab's names and arguments (get_angles, positional_encoding,
create_padding_mask, create_look_ahead_mask, scaled_dot_product_attention,
FullyConnected, EncoderLayer, Encoder) so each step can be read against it.
They run the pretrained weights of a RoBERTa-family NLI cross-encoder, which
differs from the lab's toy encoder in four documented places:

1. positions are learned vectors, not the sinusoids of positional_encoding()
   (both are kept, the app compares them);
2. embeddings are not scaled by sqrt(d_model), and a LayerNorm follows them;
3. the feed-forward block uses GELU instead of ReLU;
4. the encoder ends in a classification head (entailment / neutral / contradiction).

Every forward pass can record a trace of intermediate tensors for the app.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ---------------------------------------------------------------- lab: positions


def get_angles(pos, k, d):
    """Angles pos / 10000^(2i/d) for the sinusoidal encoding.

    pos -- column vector of positions [[0], [1], ..., [N-1]]
    k   -- row vector of dimension indices [[0, 1, ..., d-1]]
    d   -- encoding size
    """
    i = k // 2
    return pos / np.power(10000, 2 * i / np.float32(d))


def positional_encoding(positions, d):
    """(1, positions, d) sinusoidal encodings: sin on even dims, cos on odd dims."""
    angle_rads = get_angles(np.arange(positions)[:, np.newaxis],
                            np.arange(d)[np.newaxis, :],
                            d)
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return angle_rads[np.newaxis, ...].astype(np.float32)


# ---------------------------------------------------------------- lab: masks


def create_padding_mask(token_ids, pad_id=0):
    """(n, 1, m) mask: 1 for real tokens, 0 for padding (the lab's convention)."""
    seq = 1.0 - (np.asarray(token_ids) == pad_id).astype(np.float32)
    return seq[:, np.newaxis, :]


def create_look_ahead_mask(sequence_length):
    """(1, size, size) lower-triangular mask: position i may only see positions <= i."""
    return np.tril(np.ones((1, sequence_length, sequence_length), dtype=np.float32))


# ---------------------------------------------------------------- lab: attention


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def scaled_dot_product_attention(q, k, v, mask):
    """softmax(Q K^T / sqrt(d_k) + mask) V.

    q -- (..., seq_len_q, depth), k -- (..., seq_len_k, depth), v -- (..., seq_len_k, depth_v)
    mask -- broadcastable to (..., seq_len_q, seq_len_k), 1 = attend, 0 = blocked; or None

    Returns output (..., seq_len_q, depth_v) and attention_weights (..., seq_len_q, seq_len_k).
    """
    matmul_qk = q @ np.swapaxes(k, -1, -2)
    dk = np.float32(k.shape[-1])
    scaled_attention_logits = matmul_qk / np.sqrt(dk)
    if mask is not None:
        scaled_attention_logits += (1.0 - mask) * -1.0e9
    attention_weights = softmax(scaled_attention_logits, axis=-1)
    output = attention_weights @ v
    return output, attention_weights


# ---------------------------------------------------------------- building blocks


def layer_norm(x, gamma, beta, eps):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


def _erf(x):
    # Abramowitz & Stegun 7.1.26, |error| < 1.5e-7; keeps NumPy as the only dependency.
    sign = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return sign * y


def gelu(x):
    """Exact (erf) GELU, the activation BERT and RoBERTa use instead of the lab's ReLU."""
    return (0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))).astype(np.float32)


def dense(x, w, b):
    """PyTorch layout: w is (out, in)."""
    return x @ w.T + b


class FullyConnected:
    """Position-wise feed-forward network: Dense(d_ff, GELU) then Dense(d_model)."""

    def __init__(self, w1, b1, w2, b2):
        self.w1, self.b1, self.w2, self.b2 = w1, b1, w2, b2

    def __call__(self, x, trace=None):
        hidden = gelu(dense(x, self.w1, self.b1))
        if trace is not None:
            trace["ffn_hidden"] = hidden
        return dense(hidden, self.w2, self.b2)


class MultiHeadAttention:
    """Project to Q, K, V, split into heads, attend, concatenate, project back."""

    def __init__(self, num_heads, wq, bq, wk, bk, wv, bv, wo, bo):
        self.num_heads = num_heads
        self.wq, self.bq, self.wk, self.bk = wq, bq, wk, bk
        self.wv, self.bv, self.wo, self.bo = wv, bv, wo, bo

    def split_heads(self, x):
        batch, seq, d = x.shape
        return x.reshape(batch, seq, self.num_heads, d // self.num_heads).transpose(0, 2, 1, 3)

    def __call__(self, x, mask, trace=None):
        q = self.split_heads(dense(x, self.wq, self.bq))
        k = self.split_heads(dense(x, self.wk, self.bk))
        v = self.split_heads(dense(x, self.wv, self.bv))
        heads, weights = scaled_dot_product_attention(q, k, v, mask)
        batch, _, seq, _ = heads.shape
        concat = heads.transpose(0, 2, 1, 3).reshape(batch, seq, -1)
        out = dense(concat, self.wo, self.bo)
        if trace is not None:
            trace.update(q=q, k=k, v=v, attention=weights, heads=heads)
        return out, weights


class EncoderLayer:
    """Self-attention and feed-forward sub-layers, each wrapped as LayerNorm(x + sublayer(x)).

    Same order as the lab's EncoderLayer (post-LayerNorm). Dropout is omitted:
    it only acts during training.
    """

    def __init__(self, mha, ffn, ln1, ln2, eps):
        self.mha, self.ffn = mha, ffn
        self.ln1, self.ln2, self.eps = ln1, ln2, eps

    def __call__(self, x, mask, trace=None):
        self_mha_output, _ = self.mha(x, mask, trace)
        skip_x_attention = layer_norm(x + self_mha_output, *self.ln1, self.eps)
        ffn_output = self.ffn(skip_x_attention, trace)
        encoder_layer_out = layer_norm(skip_x_attention + ffn_output, *self.ln2, self.eps)
        if trace is not None:
            trace.update(attn_out=self_mha_output, after_attention=skip_x_attention,
                         ffn_out=ffn_output, output=encoder_layer_out)
        return encoder_layer_out


@dataclass
class Trace:
    """Intermediate tensors of one forward pass (batch index 0)."""
    token_ids: Optional[np.ndarray] = None
    position_ids: Optional[np.ndarray] = None
    word: Optional[np.ndarray] = None          # (T, d) token embedding rows
    position: Optional[np.ndarray] = None      # (T, d) learned position rows
    embedded: Optional[np.ndarray] = None      # (T, d) after sum and LayerNorm
    layers: list = field(default_factory=list)   # one dict per encoder layer
    cls: Optional[np.ndarray] = None           # (d,) final vector of the <s> token
    pooled: Optional[np.ndarray] = None        # (d,) after the head's dense + tanh
    logits: Optional[np.ndarray] = None        # (labels,)
    probs: Optional[np.ndarray] = None


class Encoder:
    """Embeddings (token + learned position) -> LayerNorm -> stack of EncoderLayers."""

    def __init__(self, word_emb, pos_emb, type_emb, emb_ln, layers, pad_id, eps):
        self.word_emb, self.pos_emb, self.type_emb = word_emb, pos_emb, type_emb
        self.emb_ln, self.layers, self.pad_id, self.eps = emb_ln, layers, pad_id, eps

    def position_ids(self, token_ids):
        # RoBERTa numbers real tokens from pad_id + 1 and gives padding the pad position.
        real = (token_ids != self.pad_id).astype(np.int64)
        return np.cumsum(real, axis=1) * real + self.pad_id

    def __call__(self, token_ids, mask, trace=None):
        pos_ids = self.position_ids(token_ids)
        word = self.word_emb[token_ids]
        pos = self.pos_emb[pos_ids]
        x = layer_norm(word + pos + self.type_emb[0], *self.emb_ln, self.eps)
        if trace is not None:
            trace.token_ids, trace.position_ids = token_ids[0], pos_ids[0]
            trace.word, trace.position, trace.embedded = word[0], pos[0], x[0]
        for layer in self.layers:
            step = {} if trace is not None else None
            x = layer(x, mask, step)
            if trace is not None:
                trace.layers.append({k: v[0] for k, v in (step or {}).items()})
        return x


class NLIModel:
    """Encoder + classification head on the first token (<s>), as in RobertaForSequenceClassification."""

    def __init__(self, encoder, head_dense, head_out, labels):
        self.encoder, self.head_dense, self.head_out = encoder, head_dense, head_out
        self.labels = labels  # index -> name, e.g. ["contradiction", "entailment", "neutral"]

    @classmethod
    def from_weights(cls, w, config):
        eps = config["layer_norm_eps"]
        layers = []
        for i in range(config["num_hidden_layers"]):
            p = f"roberta.encoder.layer.{i}."
            g = lambda name: w[p + name]
            mha = MultiHeadAttention(
                config["num_attention_heads"],
                g("attention.self.query.weight"), g("attention.self.query.bias"),
                g("attention.self.key.weight"), g("attention.self.key.bias"),
                g("attention.self.value.weight"), g("attention.self.value.bias"),
                g("attention.output.dense.weight"), g("attention.output.dense.bias"))
            ffn = FullyConnected(g("intermediate.dense.weight"), g("intermediate.dense.bias"),
                                 g("output.dense.weight"), g("output.dense.bias"))
            layers.append(EncoderLayer(
                mha, ffn,
                (g("attention.output.LayerNorm.weight"), g("attention.output.LayerNorm.bias")),
                (g("output.LayerNorm.weight"), g("output.LayerNorm.bias")), eps))
        e = "roberta.embeddings."
        encoder = Encoder(w[e + "word_embeddings.weight"], w[e + "position_embeddings.weight"],
                          w[e + "token_type_embeddings.weight"],
                          (w[e + "LayerNorm.weight"], w[e + "LayerNorm.bias"]),
                          layers, config["pad_token_id"], eps)
        labels = [config["id2label"][str(i)] for i in range(len(config["id2label"]))]
        return cls(encoder,
                   (w["classifier.dense.weight"], w["classifier.dense.bias"]),
                   (w["classifier.out_proj.weight"], w["classifier.out_proj.bias"]),
                   labels)

    @property
    def pad_id(self):
        return self.encoder.pad_id

    def __call__(self, token_ids, trace=None):
        """token_ids: (batch, seq) int array, padded with pad_id. Returns logits (batch, labels)."""
        token_ids = np.asarray(token_ids, dtype=np.int64)
        # (batch, 1, 1, seq): broadcasts over heads and query positions.
        mask = create_padding_mask(token_ids, self.pad_id)[:, np.newaxis]
        x = self.encoder(token_ids, mask, trace)
        cls_vec = x[:, 0]
        pooled = np.tanh(dense(cls_vec, *self.head_dense))
        logits = dense(pooled, *self.head_out)
        if trace is not None:
            trace.cls, trace.pooled = cls_vec[0], pooled[0]
            trace.logits, trace.probs = logits[0], softmax(logits[0])
        return logits

    def attention_with_mask(self, trace, layer, mask):
        """Re-run one layer's attention from its recorded Q and K under a different mask.

        Used by the app to show what a decoder's look-ahead mask would change.
        """
        q, k, v = trace.layers[layer]["q"], trace.layers[layer]["k"], trace.layers[layer]["v"]
        return scaled_dot_product_attention(q, k, v, mask)[1]
