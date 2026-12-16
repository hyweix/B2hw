"""Wire our BPE implementation into the CS336 A1 test suite."""
from tokenizer.bpe import BPETokenizer, BPETokenizerParams, train_bpe as _train_bpe


def get_tokenizer(vocab, merges, special_tokens=None):
    return BPETokenizer(BPETokenizerParams(vocab, merges, special_tokens or []))


def run_train_bpe(input_path, vocab_size, special_tokens, **kwargs):
    return _train_bpe(input_path, vocab_size, special_tokens)
