"""PROSITE motif scanning for the PDM module (PATTERN entries only; profiles are not supported).

Download prosite.dat from the PROSITE FTP area (see README). Each entry has ID / AC / PA lines.
"""
import re

_ELEM = re.compile(r"(<|>|x|[A-Z]|\[[A-Z<>]+\]|\{[A-Z]+\})(?:\((\d+)(?:,(\d+))?\))?")


def pattern_to_regex(pa):
    """PROSITE pattern -> regex string.  x=any, [ABC]=one of, {ABC}=none of, x(2,4)=repeat, < > = termini."""
    pa = pa.strip().rstrip(".")
    head = tail = ""
    if pa.startswith("<"):            # N-terminus anchor is written directly in front of the first element
        head, pa = "^", pa[1:]
    if pa.endswith(">"):              # C-terminus anchor directly after the last element
        tail, pa = "$", pa[:-1]
    parts = []
    for el in pa.split("-"):
        m = _ELEM.fullmatch(el)
        if not m:
            raise ValueError(f"unsupported PROSITE element: {el!r}")
        core, lo, hi = m.groups()
        if core == "<":
            rx = "^"
        elif core == ">":
            rx = "$"
        elif core == "x":
            rx = "."
        elif core.startswith("["):
            inner = core[1:-1]
            rx = "[" + inner.replace("<", "").replace(">", "") + "]"
            if ">" in inner:
                rx = f"(?:{rx}|$)"       # [G>] = G, or the C-terminus
            if "<" in inner:
                rx = f"(?:{rx}|^)"       # [<G] = G, or the N-terminus
        elif core.startswith("{"):
            rx = "[^" + core[1:-1] + "]"
        else:
            rx = core
        if lo:
            rx += "{%s}" % lo if not hi else "{%s,%s}" % (lo, hi)
        parts.append(rx)
    return head + "".join(parts) + tail


def parse_prosite_dat(path):
    """Read prosite.dat -> list of (accession, compiled lookahead regex) for PATTERN entries."""
    patterns, ac, pa, is_pattern = [], None, [], False

    def flush():
        if is_pattern and ac and pa:
            try:
                rx = pattern_to_regex("".join(pa))
                patterns.append((ac, re.compile("(?=(" + rx + "))")))
            except ValueError:
                pass

    with open(path) as f:
        for line in f:
            if line.startswith("//"):
                flush(); ac, pa, is_pattern = None, [], False
            elif line.startswith("ID"):
                is_pattern = line.rstrip().rstrip(".").endswith("PATTERN")
            elif line.startswith("AC"):
                ac = line[5:].strip().rstrip(";")
            elif line.startswith("PA"):
                pa.append(line[5:].strip())
    return patterns


def scan(seq, patterns):
    """All motif matches in seq as (start, matched_substring), ordered by position."""
    hits = []
    for _, rx in patterns:
        for m in rx.finditer(seq):
            if m.group(1):
                hits.append((m.start(), m.group(1)))
    return sorted(set(hits))


def pdm_words(seq, patterns, k=3):
    """3-residue words taken from every motif found in the protein (empty list if none)."""
    from .words import kmers
    words = []
    for _, sub in scan(seq, patterns):
        words += kmers(sub, k)
    return words
