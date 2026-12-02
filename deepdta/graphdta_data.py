"""GraphDTA data: drugs become molecular graphs (atoms = nodes, bonds = edges), proteins stay integer sequences.

Atom features and the protein alphabet follow the original GraphDTA code (78 features per atom, 25 amino-acid
letters, protein length 1000). Graphs are stored as padded dense tensors so no graph library is needed.
"""
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import Config
from .data import DavisData, encode, load_davis, load_raw

SYMBOLS = ["C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca", "Fe", "As", "Al", "I", "B", "V", "K", "Tl",
           "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn",
           "Zr", "Cr", "Pt", "Hg", "Pb", "Unknown"]
SMALL = list(range(11))
ATOM_DIM = len(SYMBOLS) + 3 * len(SMALL) + 1          # 44 + 33 + 1 = 78
PROTEIN_ALPHABET = "ABCDEFGHIKLMNOPQRSTUVWXYZ"       # 25 letters, ids 1..25 (0 = padding)
PROTEIN_VOCAB = {c: i + 1 for i, c in enumerate(PROTEIN_ALPHABET)}


def _one_hot_unk(x, allowed):
    x = x if x in allowed else allowed[-1]            # anything unexpected goes to the last slot
    return [float(x == a) for a in allowed]


def _implicit_valence(atom):
    from rdkit import Chem
    try:
        return atom.GetValence(Chem.ValenceType.IMPLICIT)
    except AttributeError:                            # older RDKit
        return atom.GetImplicitValence()


def atom_features(atom):
    f = (_one_hot_unk(atom.GetSymbol(), SYMBOLS) + _one_hot_unk(atom.GetDegree(), SMALL)
         + _one_hot_unk(atom.GetTotalNumHs(), SMALL) + _one_hot_unk(_implicit_valence(atom), SMALL)
         + [float(atom.GetIsAromatic())])
    return np.array(f, dtype=np.float32)


def smiles_to_graph(smiles):
    """-> (X [n_atoms, 78] with each row summing to 1, A [n_atoms, n_atoms] symmetric 0/1 adjacency)."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    X = np.stack([atom_features(a) for a in mol.GetAtoms()])
    X = X / X.sum(1, keepdims=True)                   # same row-normalisation as the original code
    n = mol.GetNumAtoms()
    A = np.zeros((n, n), dtype=np.float32)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        A[i, j] = A[j, i] = 1.0
    return X, A


def build_graph_arrays(smiles_list):
    """Pad every molecule to the largest one. -> X [D,N,78], A [D,N,N], mask [D,N] (True = real atom)."""
    graphs = [smiles_to_graph(s) for s in smiles_list]
    N = max(len(x) for x, _ in graphs)
    X = np.zeros((len(graphs), N, ATOM_DIM), dtype=np.float32)
    A = np.zeros((len(graphs), N, N), dtype=np.float32)
    M = np.zeros((len(graphs), N), dtype=bool)
    for d, (x, a) in enumerate(graphs):
        n = len(x)
        X[d, :n], A[d, :n, :n], M[d, :n] = x, a, True
    return X, A, M


@dataclass
class GraphConfig:
    data_root: str = "data/davis"
    arch: str = "gin"                  # gcn | gin | gat | gat_gcn
    protein_max_len: int = 1000
    embed_dim: int = 128
    n_filters: int = 32
    output_dim: int = 128
    dropout: float = 0.2
    gin_layers: int = 5                # depth of the GIN network (ablation knob)
    batch_size: int = 512              # original GraphDTA settings
    lr: float = 5e-4
    epochs: int = 30                   # the original used 1000
    seed: int = 42
    val_fold: int = 0

    def to_dict(self):
        return asdict(self)


@dataclass
class GraphData:
    base: DavisData
    X: np.ndarray
    A: np.ndarray
    mask: np.ndarray
    protein_enc: np.ndarray


def load_graphdta(cfg: GraphConfig) -> GraphData:
    ligands, proteins, _ = load_raw(cfg.data_root)
    base = load_davis(Config(data_root=cfg.data_root, val_fold=cfg.val_fold))
    X, A, M = build_graph_arrays([ligands[d] for d in base.drug_ids])
    prot = np.array([encode(proteins[p], PROTEIN_VOCAB, cfg.protein_max_len) for p in base.protein_ids])
    return GraphData(base, X, A, M, prot)


class GraphDataset(Dataset):
    """Item: (atom features [N,78], adjacency [N,N], atom mask [N], protein ids [L], pKd)."""

    def __init__(self, data: GraphData, idx):
        self.idx, self.base = list(idx), data.base
        self.X, self.A = torch.from_numpy(data.X), torch.from_numpy(data.A)
        self.M, self.P = torch.from_numpy(data.mask), torch.from_numpy(data.protein_enc).long()

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        k = self.idx[i]
        d, p = self.base.rows[k], self.base.cols[k]
        return self.X[d], self.A[d], self.M[d], self.P[p], torch.tensor(self.base.labels[k], dtype=torch.float)
