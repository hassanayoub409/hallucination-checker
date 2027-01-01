"""Everything the stage pages show about one (evidence, claim) pair, computed from a traced forward pass."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from .tokenizer import readable
from .transformer import (Trace, create_look_ahead_mask, dense, positional_encoding,
                          scaled_dot_product_attention, softmax)


@dataclass
class Walkthrough:
    evidence: str
    claim: str
    encoded: Any             # tokenizer.Encoded
    trace: Any               # transformer.Trace
    model: Any               # transformer.NLIModel

    @classmethod
    def run(cls, model, tokenizer, evidence, claim):
        enc = tokenizer.encode(evidence, claim)
        trace = Trace()
        model(np.array([enc.ids]), trace)
        return cls(evidence, claim, enc, trace, model)

    # ------------------------------------------------------------ basics

    @property
    def tokens(self):
        return self.encoded.tokens

    @property
    def segment(self):
        return np.array(self.encoded.segment)

    @property
    def n_layers(self):
        return len(self.trace.layers)

    @property
    def n_heads(self):
        return self.trace.layers[0]["attention"].shape[0]

    def probs(self):
        """{label: probability} of the final prediction."""
        return dict(zip(self.model.labels, self.trace.probs.tolist()))

    def split_words(self):
        """Words the tokenizer cut into several pieces, e.g. 'Revenue' -> 'Re' + 'venue'."""
        out, seen = [], set()
        ids = self.encoded.word_ids
        for i, w in enumerate(ids):
            if w is None or (self.segment[i], w) in seen:
                continue
            j = i
            while j + 1 < len(ids) and ids[j + 1] == w and self.segment[j + 1] == self.segment[i]:
                j += 1
            if j > i:
                seen.add((self.segment[i], w))
                pieces = self.tokens[i:j + 1]
                if pieces not in out:
                    out.append(pieces)
        return out

    # ------------------------------------------------------------ embeddings

    def nearest_tokens(self, position, tokenizer, k=8):
        """Vocabulary tokens whose embedding rows are closest (cosine) to this token's row."""
        table = self.model.encoder.word_emb
        if not hasattr(self.model, "_emb_norms"):
            self.model._emb_norms = np.linalg.norm(table, axis=1) + 1e-9
        q = table[self.encoded.ids[position]]
        sims = (table @ q) / (self.model._emb_norms * np.linalg.norm(q))
        best = np.argsort(-sims)[: k + 1]
        out = []
        for i in best:
            if int(i) == self.encoded.ids[position]:
                continue
            out.append((readable(tokenizer.tok.id_to_token(int(i))), float(sims[i])))
        return out[:k]

    # ------------------------------------------------------------ positions

    def learned_positions(self, n=None):
        """Position vectors this model learned, for the positions this input uses."""
        n = n or len(self.tokens)
        start = self.model.pad_id + 1
        return self.model.encoder.pos_emb[start:start + n]

    def sinusoidal_positions(self, n=None):
        n = n or len(self.tokens)
        return positional_encoding(n, self.model.encoder.pos_emb.shape[1])[0]

    @staticmethod
    def cosine_matrix(vectors):
        v = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)
        return v @ v.T

    # ------------------------------------------------------------ attention

    def attention(self, layer, head):
        return self.trace.layers[layer]["attention"][head]

    def attention_steps(self, layer, head, query):
        """The four steps of scaled dot-product attention for one query token."""
        q = self.trace.layers[layer]["q"][head, query]
        k = self.trace.layers[layer]["k"][head]
        raw = k @ q
        scaled = raw / np.sqrt(q.shape[-1])
        weights = softmax(scaled)
        return raw, scaled, weights

    def look_ahead_attention(self, layer, head):
        """The same head's attention if a decoder's look-ahead mask were applied."""
        q = self.trace.layers[layer]["q"][head]
        k = self.trace.layers[layer]["k"][head]
        v = self.trace.layers[layer]["v"][head]
        mask = create_look_ahead_mask(len(self.tokens))[0]
        return scaled_dot_product_attention(q, k, v, mask)[1]

    def cross_attention_share(self):
        """(layers, heads): average share of a claim token's attention that lands on evidence tokens."""
        claim = self.segment == 2
        evidence = self.segment == 1
        out = np.zeros((self.n_layers, self.n_heads))
        for l, layer in enumerate(self.trace.layers):
            a = layer["attention"][:, claim]          # (heads, claim queries, keys)
            out[l] = a[:, :, evidence].sum(-1).mean(-1)
        return out

    def top_links(self, layer, head, k=6):
        """Strongest claim -> evidence links of one head, skipping attention to punctuation."""
        a = self.attention(layer, head)
        claim = np.where(self.segment == 2)[0]
        evidence = np.where(self.segment == 1)[0]
        links = []
        for qi in claim:
            for ki in evidence:
                links.append((float(a[qi, ki]), int(qi), int(ki)))
        links.sort(reverse=True)
        out = []
        for w, qi, ki in links:
            if len(self.tokens[ki].strip("·.,;:'\"")) == 0:
                continue
            out.append((w, qi, ki))
            if len(out) == k:
                break
        return out

    # ------------------------------------------------------------ encoder layer

    def layer_input(self, layer):
        return self.trace.embedded if layer == 0 else self.trace.layers[layer - 1]["output"]

    def layer_stats(self, layer, position):
        L = self.trace.layers[layer]
        x = self.layer_input(layer)[position]
        out = L["output"][position]
        hidden = L["ffn_hidden"][position]
        cos = float(x @ out / (np.linalg.norm(x) * np.linalg.norm(out) + 1e-9))
        return {
            "input_norm": float(np.linalg.norm(x)),
            "attn_norm": float(np.linalg.norm(L["attn_out"][position])),
            "after_attention_norm": float(np.linalg.norm(L["after_attention"][position])),
            "ffn_norm": float(np.linalg.norm(L["ffn_out"][position])),
            "output_norm": float(np.linalg.norm(out)),
            "cos_in_out": cos,
            "active_share": float((hidden > 0).mean()),
            "hidden_size": int(hidden.shape[0]),
        }

    def layer_change(self):
        """(layers, tokens): 1 - cosine(input, output) of every token in every layer."""
        out = []
        for l in range(self.n_layers):
            x, y = self.layer_input(l), self.trace.layers[l]["output"]
            cos = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-9)
            out.append(1 - cos)
        return np.array(out)

    # ------------------------------------------------------------ stack and head

    def early_readout(self):
        """(layers + 1, labels): the head applied to the <s> vector after the embeddings and each layer.

        The head was trained only on the last layer's output, so earlier rows show
        when the decision becomes readable, not what the model "thinks" at that depth.
        """
        vecs = [self.trace.embedded[0]] + [L["output"][0] for L in self.trace.layers]
        rows = []
        for v in vecs:
            pooled = np.tanh(dense(v, *self.model.head_dense))
            rows.append(softmax(dense(pooled, *self.model.head_out)))
        return np.array(rows)
