import re

import pytest

from deepdta.prosite import parse_prosite_dat, pattern_to_regex, pdm_words, scan


def test_pattern_conversion():
    assert pattern_to_regex("[AC]-x-V-x(4)-{ED}.") == "[AC].V.{4}[^ED]"
    assert pattern_to_regex("<A-x(2,3)-G>") == "^A.{2,3}G$"
    assert pattern_to_regex("[GA>]-K") == "(?:[GA]|$)K"


def test_bad_element_rejected():
    with pytest.raises(ValueError):
        pattern_to_regex("A-?-B")


@pytest.fixture
def prosite_file(tmp_path):
    p = tmp_path / "prosite.dat"
    p.write_text(
        "ID   TOY_MOTIF; PATTERN.\n"
        "AC   PS99001;\n"
        "PA   G-x(2)-K-\n"
        "PA   [ST].\n"
        "//\n"
        "ID   TOY_PROFILE; MATRIX.\n"
        "AC   PS99002;\n"
        "MA   /GENERAL_SPEC: ALPHABET='ABC';\n"
        "//\n"
        "ID   TOY_ANCHORED; PATTERN.\n"
        "AC   PS99003;\n"
        "PA   <M-x-V.\n"
        "//\n")
    return p


def test_parse_keeps_patterns_only(prosite_file):
    pats = parse_prosite_dat(prosite_file)
    assert [ac for ac, _ in pats] == ["PS99001", "PS99003"]       # the MATRIX entry is skipped


def test_scan_finds_matches_including_overlaps(prosite_file):
    pats = parse_prosite_dat(prosite_file)
    assert scan("AAGLLKSAA", pats) == [(2, "GLLKS")]
    assert scan("MAVQ", pats) == [(0, "MAV")]                       # N-terminus anchor works
    assert scan("QMAV", pats) == []                                  # not at the N-terminus -> no match
    assert len(scan("GAAKSGBBKT", pats)) == 2


def test_pdm_words_are_3mers_of_the_matches(prosite_file):
    pats = parse_prosite_dat(prosite_file)
    assert pdm_words("AAGLLKSAA", pats, 3) == ["GLL", "LLK", "LKS"]
    assert pdm_words("AAAAAA", pats, 3) == []                        # no motif -> no words
