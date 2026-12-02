"""LMCS module: 'maximum common substructure' words for ligands (needs RDKit).

The WideDTA authors used a vocabulary of the 100K most frequent MCS from another study, which is not public.
Here we build our own: pairwise MCS between the dataset's ligands, keep the most frequent, then describe each
ligand by the vocabulary entries it contains. Slow for big ligand sets (68 drugs = 2,278 pairs is fine).
"""
import itertools
import json
from collections import Counter
from pathlib import Path


def build_mcs_vocab(smiles_list, timeout=2, min_atoms=4, top_k=2000, max_pairs=None, seed=0):
    import random
    from rdkit import Chem
    from rdkit.Chem import rdFMCS
    mols = [m for m in (Chem.MolFromSmiles(s) for s in smiles_list) if m is not None]
    pairs = list(itertools.combinations(range(len(mols)), 2))
    if max_pairs and len(pairs) > max_pairs:
        pairs = random.Random(seed).sample(pairs, max_pairs)
    counts = Counter()
    for i, j in pairs:
        r = rdFMCS.FindMCS([mols[i], mols[j]], timeout=timeout, ringMatchesRingOnly=True, completeRingsOnly=True)
        if r.numAtoms >= min_atoms and r.smartsString:
            counts[r.smartsString] += 1
    return [w for w, _ in counts.most_common(top_k)]


def load_or_build_mcs_vocab(smiles_list, cache_path=None, **kw):
    if cache_path and Path(cache_path).exists():
        return json.loads(Path(cache_path).read_text())
    vocab = build_mcs_vocab(smiles_list, **kw)
    if cache_path:
        Path(cache_path).write_text(json.dumps(vocab))
    return vocab


def compile_vocab(vocab):
    from rdkit import Chem
    out = []
    for w in vocab:
        q = Chem.MolFromSmarts(w)
        if q is not None:
            out.append((w, q))
    return out


def lmcs_words(smiles, compiled):
    """The vocabulary substructures that occur inside this ligand (in vocabulary/frequency order)."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    return [w for w, q in compiled if mol.HasSubstructMatch(q)]
