"""Fast incremental BPE trainer (heap-based), functionally equivalent to A1 spec."""
from __future__ import annotations
import heapq
from collections import defaultdict
from tokenizer.bpe import PATTERN

def train_bpe_fast(input_path, vocab_size, special_tokens=None):
    special_tokens = special_tokens or []
    vocab = {i: bytes([i]) for i in range(256)}
    next_id = 256
    for t in special_tokens:
        vocab[next_id] = t.encode('utf-8')
        next_id += 1
    with open(input_path, 'rb') as f:
        text = f.read().decode('utf-8', errors='ignore')
    word_counts = defaultdict(int)
    for piece in PATTERN.findall(text):
        word_counts[tuple(piece.encode('utf-8'))] += 1
    pair_to_words = defaultdict(set)
    for w in word_counts:
        for p in set(zip(w, w[1:])):
            pair_to_words[p].add(w)
    heap = []; version = {}; counter = 0
    for p, ws in pair_to_words.items():
        freq = sum(word_counts[w] for w in ws)
        heapq.heappush(heap, (-freq, counter, p)); version[p] = counter; counter += 1
    merges = []
    for _ in range(vocab_size - next_id):
        best = None
        while heap:
            nf, ver, p = heapq.heappop(heap)
            if version.get(p) != ver: continue
            ws = pair_to_words.get(p)
            if ws and sum(word_counts[w] for w in ws) == -nf:
                best = p; break
        if best is None: break
        a, b = best; nid = next_id
        vocab[nid] = vocab[a] + vocab[b]
        merges.append((vocab[a], vocab[b])); next_id += 1
        touched = set()
        for w in list(pair_to_words.get(best, set())):
            cnt = word_counts[w]
            for p in set(zip(w, w[1:])):
                pair_to_words[p].discard(w); touched.add(p)
            nw = []; i = 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    nw.append(nid); i += 2
                else:
                    nw.append(w[i]); i += 1
            nw = tuple(nw)
            del word_counts[w]; word_counts[nw] = word_counts.get(nw, 0) + cnt
            for p in set(zip(nw, nw[1:])):
                pair_to_words[p].add(nw); touched.add(p)
        pair_to_words.pop(best, None)
        for p in touched:
            ws = pair_to_words.get(p)
            if ws:
                freq = sum(word_counts[w] for w in ws)
                ver = counter; counter += 1
                heapq.heappush(heap, (-freq, ver, p)); version[p] = ver
    return vocab, merges
