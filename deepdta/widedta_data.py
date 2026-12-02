"""WideDTA data: build the word-based inputs (PS, LS, PDM, LMCS) on top of the DeepDTA pairs and split."""
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import Config
from .data import DavisData, load_davis, load_raw
from .words import build_word_vocab, encode_words, kmers, smiles_converter

SIDE = {"ps": "protein", "pdm": "protein", "ls": "ligand", "lmcs": "ligand"}
DEFAULT_MAX_LEN = {"ps": 1000, "ls": 85, "pdm": 500, "lmcs": 30}   # Davis values from the WideDTA paper


@dataclass
class WideConfig:
    data_root: str = "data/davis"
    modules: tuple = ("ps", "ls")                 # any of: ps, ls, pdm, lmcs
    max_len: dict = field(default_factory=lambda: dict(DEFAULT_MAX_LEN))
    ps_k: int = 3                                 # protein word = 3 residues
    ls_k: int = 8                                 # ligand word = 8 characters
    pdm_k: int = 3
    deepsmiles: bool = True
    prosite_path: str = None                      # needed only for the pdm module
    mcs_cache: str = None                         # optional cache for the lmcs vocabulary
    embed_dim: int = 128
    filters: tuple = (32, 64)                     # two conv layers per module (paper)
    kernel: int = 6                               # NOT stated in the preprint - our choice, tune it
    dropout: float = 0.3                          # paper value
    batch_size: int = 256
    lr: float = 1e-3
    epochs: int = 30
    seed: int = 42
    val_fold: int = 0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["modules"], d["filters"] = tuple(d["modules"]), tuple(d["filters"])
        return cls(**d)


@dataclass
class WideData:
    base: DavisData        # pairs (rows/cols), pKd labels, train/val/test indices
    arrays: dict           # module -> [n_proteins or n_drugs, max_len] integer array
    vocabs: dict           # module -> {word: id}
    modules: list


def load_widedta(cfg: WideConfig) -> WideData:
    ligands, proteins, _ = load_raw(cfg.data_root)
    base = load_davis(Config(data_root=cfg.data_root, val_fold=cfg.val_fold))
    seqs = [proteins[p] for p in base.protein_ids]
    smis = [ligands[d] for d in base.drug_ids]

    words = {}
    for m in cfg.modules:
        if m == "ps":
            words[m] = [kmers(s, cfg.ps_k) for s in seqs]
        elif m == "ls":
            conv = smiles_converter(cfg.deepsmiles)
            words[m] = [kmers(conv(s), cfg.ls_k) for s in smis]
        elif m == "pdm":
            from .prosite import parse_prosite_dat, pdm_words
            if not cfg.prosite_path:
                raise ValueError("the pdm module needs --prosite /path/to/prosite.dat")
            pats = parse_prosite_dat(cfg.prosite_path)
            words[m] = [pdm_words(s, pats, cfg.pdm_k) for s in seqs]
        elif m == "lmcs":
            from .lmcs import compile_vocab, lmcs_words, load_or_build_mcs_vocab
            comp = compile_vocab(load_or_build_mcs_vocab(smis, cfg.mcs_cache))
            words[m] = [lmcs_words(s, comp) for s in smis]
        else:
            raise ValueError(f"unknown module {m!r}; choose from {sorted(SIDE)}")

    vocabs = {m: build_word_vocab(w) for m, w in words.items()}
    arrays = {m: np.array([encode_words(w, vocabs[m], cfg.max_len[m]) for w in words[m]]) for m in words}
    return WideData(base, arrays, vocabs, list(cfg.modules))


class WideDataset(Dataset):
    """Each item: one integer tensor per module (protein-side modules indexed by protein, ligand-side by drug), then pKd."""

    def __init__(self, data: WideData, idx):
        self.idx, self.modules, self.base = list(idx), data.modules, data.base
        self.t = {m: torch.from_numpy(a).long() for m, a in data.arrays.items()}

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        k = self.idx[i]
        xs = [self.t[m][self.base.cols[k] if SIDE[m] == "protein" else self.base.rows[k]] for m in self.modules]
        return (*xs, torch.tensor(self.base.labels[k], dtype=torch.float))
