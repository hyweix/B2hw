"""Byte-level BPE tokenizer matching CS336 Assignment 1 spec.

Vocab maps int -> raw bytes; merges is an ordered list of (bytes, bytes).
Serialization uses \\xNN hex escapes so tokens containing spaces/newlines are safe.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import BinaryIO

import regex

# GPT-2 style pre-tokenization pattern (Unicode-aware; requires the `regex` module).
PAT = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PATTERN = regex.compile(PAT)


@dataclass
class BPETokenizerParams:
    vocab: dict[int, bytes]
    merges: list[tuple[bytes, bytes]]
    special_tokens: list[str]


class BPETokenizer:
    """Encode/decode with ordered BPE merges and protected special tokens."""

    def __init__(self, params: BPETokenizerParams):
        self.vocab = params.vocab
        self.merges = params.merges
        self.special_tokens = params.special_tokens
        self.token_to_id = {tok: i for i, tok in self.vocab.items()}
        self.merge_ranks: dict[tuple[int, int], int] = {}
        for rank, (a, b) in enumerate(self.merges):
            ia = self.token_to_id.get(a)
            ib = self.token_to_id.get(b)
            if ia is not None and ib is not None:
                self.merge_ranks[(ia, ib)] = rank

    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in PATTERN.findall(text):
            part = list(piece.encode("utf-8"))
            while len(part) > 1:
                best_rank = None
                best_pair = None
                for i in range(len(part) - 1):
                    r = self.merge_ranks.get((part[i], part[i + 1]))
                    if r is not None and (best_rank is None or r < best_rank):
                        best_rank = r
                        best_pair = (part[i], part[i + 1])
                if best_pair is None:
                    break
                new_id = self.token_to_id[self.vocab[best_pair[0]] + self.vocab[best_pair[1]]]
                merged = []
                i = 0
                while i < len(part):
                    if i + 1 < len(part) and (part[i], part[i + 1]) == best_pair:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(part[i])
                        i += 1
                part = merged
            ids.extend(part)
        return ids

    def encode(self, string: str) -> list[int]:
        if not self.special_tokens:
            return self._encode_ordinary(string)
        pattern = "(" + "|".join(regex.escape(t) for t in self.special_tokens) + ")"
        parts = regex.split(pattern, string)
        out: list[int] = []
        for part in parts:
            if part in self.special_tokens:
                out.append(self.token_to_id[part.encode("utf-8")])
            elif part:
                out.extend(self._encode_ordinary(part))
        return out

    def decode(self, indices: list[int]) -> str:
        return b"".join(self.vocab[i] for i in indices).decode("utf-8", errors="replace")

    @staticmethod
    def _b2s(tok: bytes) -> str:
        return "".join("\\x%02x" % b for b in tok)

    @staticmethod
    def _s2b(s: str) -> bytes:
        return bytes(int(s[k + 2:k + 4], 16) for k in range(0, len(s), 4))

    @classmethod
    def load(cls, vocab_path, merges_path, special_tokens=None):
        with open(vocab_path, encoding="utf-8") as f:
            raw = json.load(f)
        vocab = {int(i): cls._s2b(tok) for tok, i in raw.items()}
        merges = []
        with open(merges_path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(" ")
                if len(parts) == 2:
                    merges.append((cls._s2b(parts[0]), cls._s2b(parts[1])))
        return cls(BPETokenizerParams(vocab, merges, special_tokens or []))

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        raw_vocab = {self._b2s(tok): i for i, tok in self.vocab.items()}
        with open(os.path.join(path, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(raw_vocab, f)
        with open(os.path.join(path, "merges.txt"), "w", encoding="utf-8") as f:
            f.write("#version: 0.2\n")
            for a, b in self.merges:
                f.write(self._b2s(a) + " " + self._b2s(b) + "\n")


def train_bpe_reference(input_path, vocab_size, special_tokens=None):
    """Reference-semantics full-recompute BPE (for correctness tests on small corpora)."""
    special_tokens = special_tokens or []
    vocab = {i: bytes([i]) for i in range(256)}
    next_id = 256
    for t in special_tokens:
        vocab[next_id] = t.encode("utf-8")
        next_id += 1
    with open(input_path, "rb") as f:
        text = f.read().decode("utf-8", errors="ignore")
    words = [tuple(p.encode("utf-8")) for p in PATTERN.findall(text)]
    merges = []
    for _ in range(vocab_size - next_id):
        stats = {}
        for w in words:
            for a, b in zip(w, w[1:]):
                stats[(a, b)] = stats.get((a, b), 0) + 1
        if not stats:
            break
        best = max(stats, key=stats.get)
        nid = next_id
        vocab[nid] = vocab[best[0]] + vocab[best[1]]
        merges.append((vocab[best[0]], vocab[best[1]]))
        next_id += 1
        new_words = []
        for w in words:
            nw = []
            i = 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == best[0] and w[i + 1] == best[1]:
                    nw.append(nid)
                    i += 2
                else:
                    nw.append(w[i])
                    i += 1
            new_words.append(tuple(nw))
        words = new_words
    return vocab, merges


def train_bpe(input_path, vocab_size, special_tokens=None):
    """Alias used by tests: reference semantics."""
    return train_bpe_reference(input_path, vocab_size, special_tokens)
