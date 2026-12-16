p = 'tokenizer/bpe.py'
s = open(p).read()
# Replace load method body (from @classmethod load to def save)
i = s.index('    @classmethod\n    def load(')
j = s.index('    def save(', i)
new_load = '''    @staticmethod
    def _b2s(tok: bytes) -> str:
        return ''.join('\\x%02x' % b for b in tok)

    @staticmethod
    def _s2b(s: str) -> bytes:
        return bytes(int(s[k+2:k+4], 16) for k in range(0, len(s), 4))

    @classmethod
    def load(cls, vocab_path, merges_path, special_tokens=None):
        with open(vocab_path, encoding='utf-8') as f:
            raw = json.load(f)
        vocab = {int(i): cls._s2b(tok) for tok, i in raw.items()}
        merges = []
        with open(merges_path, encoding='utf-8') as f:
            for line in f:
                line = line.rstrip('\n')
                if not line or line.startswith('#'):
                    continue
                parts = line.split(' ')
                if len(parts) == 2:
                    merges.append((cls._s2b(parts[0]), cls._s2b(parts[1])))
        return cls(BPETokenizerParams(vocab, merges, special_tokens or []))

'''
s = s[:i] + new_load + s[j:]
# Replace save method body (from def save to end of class, before def train_bpe)
i = s.index('    def save(')
j = s.index('\n\ndef train_bpe(', i)
new_save = '''    def save(self, path):
        os.makedirs(path, exist_ok=True)
        raw_vocab = {self._b2s(tok): i for i, tok in self.vocab.items()}
        with open(os.path.join(path, 'vocab.json'), 'w', encoding='utf-8') as f:
            json.dump(raw_vocab, f)
        with open(os.path.join(path, 'merges.txt'), 'w', encoding='utf-8') as f:
            f.write('#version: 0.2\n')
            for a, b in self.merges:
                f.write(self._b2s(a) + ' ' + self._b2s(b) + '\n')
'''
s = s[:i] + new_save + s[j:]
open(p, 'w').write(s)
print('patched')
