"""Train BPE tokenizer (vocab_size=10000) on TinyStories sample and save."""
import os, json, time
from tokenizer.fast_bpe import train_bpe_fast as train_bpe
from tokenizer.bpe import BPETokenizer, BPETokenizerParams

sample = 'tests/fixtures/tinystories_sample_5M.txt'
special = ['<|endoftext|>']
t = time.time()
print('training BPE on', sample, flush=True)
vocab, merges = train_bpe(sample, 10000, special)
print(f'done in {time.time()-t:.1f}s: vocab={len(vocab)} merges={len(merges)}', flush=True)
tok = BPETokenizer(BPETokenizerParams(vocab, merges, special))
outdir = 'data/tokenizer'
tok.save(outdir)
# roundtrip check
s = 'Once upon a time there was a little girl named Lucy. She loved to play in the garden.'
assert tok.decode(tok.encode(s)) == s
print('roundtrip OK; ids sample:', tok.encode(s)[:20], flush=True)
