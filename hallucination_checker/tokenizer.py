"""Byte-level BPE tokenization of (evidence, claim) pairs, via the checkpoint's tokenizer.json."""

from dataclasses import dataclass

import numpy as np
from tokenizers import Tokenizer


@dataclass
class Encoded:
    ids: list
    tokens: list        # readable pieces, with a leading space shown as "·"
    segment: list       # 0 = special, 1 = evidence, 2 = claim
    word_ids: list


class PairTokenizer:
    """Encodes `<s> evidence </s></s> claim </s>`, truncating the evidence if needed."""

    def __init__(self, path, max_length=512):
        self.tok = Tokenizer.from_file(str(path))
        self.tok.no_padding()
        self.tok.no_truncation()
        self.max_length = max_length
        self.pad_id = self.tok.token_to_id("<pad>")
        self.vocab_size = self.tok.get_vocab_size()

    def count(self, text):
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def encode(self, evidence, claim):
        claim_ids = self.tok.encode(claim, add_special_tokens=False)
        budget = self.max_length - len(claim_ids.ids) - 4
        ev = self.tok.encode(evidence, add_special_tokens=False)
        ev_ids, ev_tokens, ev_words = ev.ids[:budget], ev.tokens[:budget], ev.word_ids[:budget]
        s, e = self.tok.token_to_id("<s>"), self.tok.token_to_id("</s>")
        ids = [s] + ev_ids + [e, e] + claim_ids.ids + [e]
        tokens = (["<s>"] + ev_tokens + ["</s>", "</s>"] + claim_ids.tokens + ["</s>"])
        segment = [0] + [1] * len(ev_ids) + [0, 0] + [2] * len(claim_ids.ids) + [0]
        word_ids = [None] + ev_words + [None, None] + claim_ids.word_ids + [None]
        return Encoded(ids, [readable(t) for t in tokens], segment, word_ids)

    def batch(self, pairs):
        """Encode pairs and pad them into a (batch, seq) array."""
        encoded = [self.encode(ev, cl) for ev, cl in pairs]
        width = max(len(x.ids) for x in encoded)
        ids = np.full((len(encoded), width), self.pad_id, dtype=np.int64)
        for i, x in enumerate(encoded):
            ids[i, :len(x.ids)] = x.ids
        return ids, encoded


def readable(token):
    """Turn byte-level BPE symbols into text: 'Ġ' (a leading space) becomes '·'."""
    if token in ("<s>", "</s>", "<pad>", "<unk>"):
        return token
    try:
        raw = bytes(_BYTE_DECODER[c] for c in token).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return token
    return "·" + raw[1:] if raw.startswith(" ") else raw


def _bytes_to_unicode():
    # GPT-2's reversible byte -> printable character table.
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


_BYTE_DECODER = {v: k for k, v in _bytes_to_unicode().items()}
