from tokenizer.bpe import train_bpe
from tests.common import gpt2_bytes_to_unicode
dec = {v:k for k,v in gpt2_bytes_to_unicode().items()}
v,m = train_bpe('tests/fixtures/corpus.en', 500, ['<|endoftext|>'])
ref = [tuple(bytes([dec[ch] for ch in t]) for t in line.strip().split(' ')) for line in open('tests/fixtures/train-bpe-reference-merges.txt') if line.strip()]
print('merges match:', m == ref, 'len', len(m), len(ref))
if m != ref:
    for i in range(min(len(m), len(ref))):
        if m[i] != ref[i]:
            print('first diff at', i, m[i], ref[i])
            break
