p = 'tokenizer/bpe.py'
s = open(p).read()
start = s.index('def train_bpe(')
new_func = '''def train_bpe(
    input_path,
    vocab_size,
    special_tokens=None,
):
    special_tokens = special_tokens or []
    special_bytes = [t.encode('utf-8') for t in special_tokens]
    vocab = {i: bytes([i]) for i in range(256)}
    next_id = 256
    for sb in special_bytes:
        vocab[next_id] = sb
        next_id += 1
    with open(input_path, 'rb') as f:
        text = f.read().decode('utf-8', errors='ignore')
    words = [tuple(pp.encode('utf-8')) for pp in PATTERN.findall(text)]
    merges = []
    for _ in range(vocab_size - next_id):
        stats = {}
        for word in words:
            for a, b in zip(word, word[1:]):
                key = (a, b)
                stats[key] = stats.get(key, 0) + 1
        if not stats:
            break
        best = max(stats, key=stats.get)
        new_id = next_id
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]
        merges.append((vocab[best[0]], vocab[best[1]]))
        next_id += 1
        new_words = []
        for word in words:
            nw = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == best[0] and word[i + 1] == best[1]:
                    nw.append(new_id)
                    i += 2
                else:
                    nw.append(word[i])
                    i += 1
            new_words.append(tuple(nw))
        words = new_words
    return vocab, merges
'''
open(p, 'w').write(s[:start] + new_func)
print('patched')
