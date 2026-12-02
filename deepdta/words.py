"""Turn strings into 'words' (overlapping k-mers) and then into padded integer arrays."""


def kmers(seq, k):
    """All overlapping substrings of length k: kmers('MTVKT', 3) -> ['MTV', 'TVK', 'VKT']."""
    return [seq[i:i + k] for i in range(len(seq) - k + 1)]


def build_word_vocab(word_lists):
    """Word -> integer. 0 is reserved for padding / unknown, so real ids start at 1."""
    words = sorted({w for ws in word_lists for w in ws})
    return {w: i + 1 for i, w in enumerate(words)}


def encode_words(words, vocab, max_len):
    """Truncate to max_len words, map to ids, right-pad with 0."""
    ids = [vocab.get(w, 0) for w in words[:max_len]]
    ids += [0] * (max_len - len(ids))
    return ids


def smiles_converter(use_deepsmiles=True):
    """Return a function SMILES -> (Deep)SMILES. DeepSMILES rewrites ring digits and brackets (WideDTA uses it)."""
    if not use_deepsmiles:
        return lambda s: s
    try:
        import deepsmiles
    except ImportError as e:
        raise ImportError("DeepSMILES is not installed: run `pip install deepsmiles` "
                          "or pass --no-deepsmiles to use plain SMILES") from e
    conv = deepsmiles.Converter(rings=True, branches=True)
    return conv.encode
