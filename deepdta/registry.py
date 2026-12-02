"""Build any of the models with its own data pipeline, on the same Davis pairs and split.

Ablation hooks: `overrides` changes config fields, `ablate` blanks one input ("drug" or "protein"),
`train_frac` keeps only a fraction of the training pairs.
"""
from torch.utils.data import DataLoader, Dataset
import torch

MODELS = ["deepdta", "widedta", "graphdta_gcn", "graphdta_gin", "graphdta_gat", "graphdta_gat_gcn"]
DEFAULTS = {"deepdta": (1e-3, 256), "widedta": (1e-3, 256)}          # (lr, batch size) from each paper / our DeepDTA runs
GRAPH_DEFAULT = (5e-4, 512)                                          # GraphDTA's own settings


def _subset(base, n_train, n_eval, train_frac=1.0):
    if n_train:
        base.train_idx = base.train_idx[:n_train]
        base.val_idx = base.val_idx[:n_eval or max(n_train // 4, 1)]
        base.test_idx = base.test_idx[:n_eval or max(n_train // 4, 1)]
    if train_frac < 1.0:
        base.train_idx = base.train_idx[:max(1, int(len(base.train_idx) * train_frac))]


class ZeroInputs(Dataset):
    """Wrap a dataset and replace the chosen input tensors by zeros (= 'this input is not available')."""

    def __init__(self, ds, positions):
        self.ds, self.positions = ds, set(positions)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return tuple(torch.zeros_like(t) if k in self.positions else t for k, t in enumerate(self.ds[i]))


def build_experiment(name, data_root="data/davis", subset=0, eval_subset=0, lr=None, batch_size=None,
                     deepsmiles=True, protein_max_len=None, overrides=None, ablate=None, train_frac=1.0):
    """-> dict(model, loaders=(train, val, test), lr, batch_size, config, extra, sizes). Seeds must be set by the caller."""
    if ablate not in (None, "drug", "protein"):
        raise ValueError("ablate must be None, 'drug' or 'protein'")
    ov = dict(overrides or {})
    d_lr, d_bs = DEFAULTS.get(name, GRAPH_DEFAULT)
    lr, bs = ov.pop("lr", None) or lr or d_lr, ov.pop("batch_size", None) or batch_size or d_bs
    mk = lambda ds, idx, shuffle: DataLoader(ds(idx), batch_size=bs, shuffle=shuffle)
    zero = None

    if name == "deepdta":
        from .config import Config
        from .data import AffinityDataset, load_davis
        from .model import DeepDTA
        cfg = Config(data_root=data_root, **ov)
        data = load_davis(cfg); _subset(data, subset, eval_subset, train_frac)
        ds = lambda idx: AffinityDataset(data, idx)
        model = DeepDTA(len(data.smiles_vocab), len(data.protein_vocab), cfg)
        base, extra = data, {"smiles_vocab": data.smiles_vocab, "protein_vocab": data.protein_vocab}
        zero = {"drug": [0], "protein": [1]}
    elif name == "widedta":
        from .widedta_data import DEFAULT_MAX_LEN, SIDE, WideConfig, WideDataset, load_widedta
        from .widedta_model import WideDTA
        max_len = dict(DEFAULT_MAX_LEN)
        for k in [k for k in ov if k.endswith("_len") and k[:-4] in max_len]:
            max_len[k[:-4]] = ov.pop(k)
        if "modules" in ov:
            ov["modules"] = tuple(ov["modules"])
        ov.setdefault("deepsmiles", deepsmiles)
        cfg = WideConfig(data_root=data_root, max_len=max_len, **ov)
        data = load_widedta(cfg); _subset(data.base, subset, eval_subset, train_frac)
        ds = lambda idx: WideDataset(data, idx)
        model = WideDTA({m: len(v) for m, v in data.vocabs.items()}, cfg)
        base, extra = data.base, {"vocabs": data.vocabs}
        zero = {"drug": [i for i, m in enumerate(cfg.modules) if SIDE[m] == "ligand"],
                "protein": [i for i, m in enumerate(cfg.modules) if SIDE[m] == "protein"]}
    elif name.startswith("graphdta_"):
        from .graphdta_data import GraphConfig, GraphDataset, load_graphdta
        from .graphdta_model import build_graphdta
        kw = {"protein_max_len": protein_max_len} if protein_max_len else {}
        cfg = GraphConfig(data_root=data_root, arch=name[len("graphdta_"):], **{**kw, **ov})
        data = load_graphdta(cfg); _subset(data.base, subset, eval_subset, train_frac)
        ds = lambda idx: GraphDataset(data, idx)
        model = build_graphdta(cfg)
        base, extra = data.base, {}
        zero = {"drug": [0, 1], "protein": [3]}              # atom features + adjacency | protein ids (atom mask is kept)
    else:
        raise ValueError(f"unknown model {name!r}; choose from {MODELS}")

    if ablate:
        inner = ds
        ds = lambda idx: ZeroInputs(inner(idx), zero[ablate])
    loaders = (mk(ds, base.train_idx, True), mk(ds, base.val_idx, False), mk(ds, base.test_idx, False))
    return {"model": model, "loaders": loaders, "lr": lr, "batch_size": bs, "config": cfg.to_dict(), "extra": extra,
            "sizes": (len(base.train_idx), len(base.val_idx), len(base.test_idx))}
