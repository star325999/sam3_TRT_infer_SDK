from __future__ import annotations

import gzip
import html
import string
from functools import lru_cache
from pathlib import Path

import ftfy
import numpy as np
import regex as re


@lru_cache()
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for value in range(256):
        if value not in bs:
            bs.append(value)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def _pairs(word):
    return set(zip(word[:-1], word[1:]))


class SimpleTokenizer:
    """NumPy implementation of the exact CLIP BPE tokenizer used by SAM3."""

    def __init__(self, bpe_path: str | Path, context_length: int = 32):
        with gzip.open(bpe_path, "rt", encoding="utf-8") as stream:
            merges = stream.read().split("\n")[1 : 49152 - 256 - 2 + 1]
        merges = [tuple(item.split()) for item in merges]
        chars = list(_bytes_to_unicode().values())
        vocab = chars + [value + "</w>" for value in chars] + ["".join(item) for item in merges]
        vocab += ["<start_of_text>", "<end_of_text>"]
        self.encoder = dict(zip(vocab, range(len(vocab))))
        self.ranks = dict(zip(merges, range(len(merges))))
        self.cache = {}
        self.byte_encoder = _bytes_to_unicode()
        self.sot = self.encoder["<start_of_text>"]
        self.eot = self.encoder["<end_of_text>"]
        self.context_length = context_length
        self.pattern = re.compile(r"<start_of_text>|<end_of_text>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+", re.IGNORECASE)

    def _bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = _pairs(word)
        while pairs:
            pair = min(pairs, key=lambda item: self.ranks.get(item, float("inf")))
            if pair not in self.ranks:
                break
            first, second = pair
            merged = []
            index = 0
            while index < len(word):
                try:
                    found = word.index(first, index)
                    merged.extend(word[index:found])
                    index = found
                except ValueError:
                    merged.extend(word[index:])
                    break
                if index < len(word) - 1 and word[index:index + 2] == (first, second):
                    merged.append(first + second)
                    index += 2
                else:
                    merged.append(word[index])
                    index += 1
            word = tuple(merged)
            if len(word) == 1:
                break
            pairs = _pairs(word)
        result = " ".join(word)
        self.cache[token] = result
        return result

    def encode(self, prompt: str) -> np.ndarray:
        text = html.unescape(html.unescape(ftfy.fix_text(prompt))).strip().lower()
        text = re.sub(r"\s+", " ", text)
        tokens = [self.sot]
        for item in re.findall(self.pattern, text):
            encoded = "".join(self.byte_encoder[value] for value in item.encode("utf-8"))
            tokens.extend(self.encoder[piece] for piece in self._bpe(encoded).split(" "))
        tokens.append(self.eot)
        if len(tokens) > self.context_length:
            tokens = tokens[: self.context_length]
            tokens[-1] = self.eot
        output = np.zeros((1, self.context_length), dtype=np.int64)
        output[0, : len(tokens)] = tokens
        return output
