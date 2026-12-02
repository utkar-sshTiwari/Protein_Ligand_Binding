import pytest

from deepdta.words import build_word_vocab, encode_words, kmers, smiles_converter


def test_kmers_overlap_and_short_input():
    assert kmers("MTVKT", 3) == ["MTV", "TVK", "VKT"]
    assert kmers("AB", 3) == []


def test_word_vocab_reserves_zero():
    v = build_word_vocab([["AAA", "AAB"], ["AAA", "ZZZ"]])
    assert v == {"AAA": 1, "AAB": 2, "ZZZ": 3}


def test_encode_words_pad_truncate_unknown():
    v = {"AAA": 1, "AAB": 2}
    assert encode_words(["AAA", "AAB"], v, 4) == [1, 2, 0, 0]
    assert encode_words(["AAA", "AAB", "AAA"], v, 2) == [1, 2]
    assert encode_words(["AAA", "XXX"], v, 3) == [1, 0, 0]


def test_deepsmiles_roundtrip():
    deepsmiles = pytest.importorskip("deepsmiles")
    smi = "C(C1CCCC1)N2CCCC2"
    enc = smiles_converter(True)(smi)
    assert enc != smi
    assert deepsmiles.Converter(rings=True, branches=True).decode(enc) == smi


def test_plain_smiles_is_identity():
    assert smiles_converter(False)("CCO") == "CCO"
