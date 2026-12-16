"""Tokenize TinyStories train/valid into int32 numpy arrays."""
import os, json, hashlib, time
import numpy as np
from tokenizer.bpe import BPETokenizer

special = ['<|endoftext|>']
tok = BPETokenizer.load('data/tokenizer/vocab.json', 'data/tokenizer/merges.txt', special)
EOT = tok.token_to_id['<|endoftext|>'.encode('utf-8')]

def tokenize_file(path, max_chars=None):
    t = time.time()
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read() if max_chars is None else f.read(max_chars)
    stories = text.split('<|endoftext|>')
    ids = []
    for i, st in enumerate(stories):
        if i: ids.append(EOT)
        ids.extend(tok.encode(st))
    arr = np.array(ids, dtype=np.int32)
    print(f'  {path}: {len(arr):,} tokens in {time.time()-t:.1f}s', flush=True)
    return arr

print('tokenizing train...', flush=True)
train = tokenize_file('data/raw/tinystories_train_head200m.txt')
print('tokenizing valid...', flush=True)
valid = tokenize_file('data/raw/TinyStoriesV2-GPT4-valid.txt')

np.save('data/tokenized/train_tokens.npy', train)
np.save('data/tokenized/val_tokens.npy', valid)
info = dict(vocab_size=len(tok.vocab), train_tokens=int(len(train)), val_tokens=int(len(valid)),
            eot_id=EOT, tokenizer='data/tokenizer',
            train_md5=hashlib.md5(open('data/raw/tinystories_train_head200m.txt','rb').read()[:2**20]).hexdigest())
json.dump(info, open('data/tokenized/info.json','w'), indent=2)
print('saved. info:', info, flush=True)
