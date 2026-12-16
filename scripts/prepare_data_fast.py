"""Fast tokenization of TinyStories into int32 numpy arrays.

Uses a per-pretoken LRU cache and streams output in chunks to avoid huge Python lists.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import OrderedDict

import numpy as np

from tokenizer.bpe import BPETokenizer, PATTERN

CACHE_SIZE = 200000


def encode_cached(tok, text, cache):
    ids = []
    for piece in PATTERN.findall(text):
        hit = cache.get(piece)
        if hit is None:
            hit = tok._encode_ordinary(piece)
            cache[piece] = hit
        ids.extend(hit)
    return ids


def tokenize_file(path, out_path, tok, eot_id, chunk_tokens=2_000_000):
    t0 = time.time()
    cache = OrderedDict()
    buf = []
    total = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        story = []
        for line in f:
            story.append(line)
            if line.strip() == "<|endoftext|>":
                text = "".join(story[:-1])
                buf.extend(encode_cached(tok, text, cache))
                buf.append(eot_id)
                story = []
                if len(buf) >= chunk_tokens:
                    arr = np.asarray(buf, dtype=np.int32)
                    _append(out_path, arr)
                    total += len(arr)
                    buf = []
                    print(f"  {os.path.basename(path)}: {total:,} tokens {time.time()-t0:.0f}s cache={len(cache)}", flush=True)
        if story:
            buf.extend(encode_cached(tok, "".join(story), cache))
    if buf:
        arr = np.asarray(buf, dtype=np.int32)
        _append(out_path, arr)
        total += len(arr)
    print(f"  {os.path.basename(path)} DONE: {total:,} tokens in {time.time()-t0:.1f}s", flush=True)
    return total


def _append(path, arr):
    with open(path, "ab") as f:
        f.write(arr.tobytes())


def read_array(path):
    return np.fromfile(path, dtype=np.int32)


def main():
    special = ["<|endoftext|>"]
    tok = BPETokenizer.load("data/tokenizer/vocab.json", "data/tokenizer/merges.txt", special)
    eot = tok.token_to_id["<|endoftext|>".encode("utf-8")]
    os.makedirs("data/tokenized", exist_ok=True)
    train_raw = "data/raw/tinystories_train_head200m.txt"
    valid_raw = "data/raw/TinyStoriesV2-GPT4-valid.txt"
    train_out = "data/tokenized/train_tokens.int32"
    valid_out = "data/tokenized/val_tokens.int32"
    for p in (train_out, valid_out):
        if os.path.exists(p):
            os.remove(p)
    print("tokenizing train...", flush=True)
    n_train = tokenize_file(train_raw, train_out, tok, eot)
    print("tokenizing valid...", flush=True)
    n_valid = tokenize_file(valid_raw, valid_out, tok, eot)
    info = dict(
        vocab_size=len(tok.vocab),
        train_tokens=int(n_train),
        val_tokens=int(n_valid),
        eot_id=eot,
        tokenizer="data/tokenizer",
        train_md5=hashlib.md5(open(train_raw, "rb").read()[:1 << 20]).hexdigest(),
    )
    json.dump(info, open("data/tokenized/info.json", "w"), indent=2)
    print("saved info:", info, flush=True)


if __name__ == "__main__":
    main()
