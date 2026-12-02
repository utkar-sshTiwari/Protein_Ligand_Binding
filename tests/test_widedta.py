import json
import pickle

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from deepdta.engine import evaluate, train_one_epoch
from deepdta.widedta_data import WideConfig, WideDataset, load_widedta
from deepdta.widedta_model import WideDTA

LIG = {"d1": "CCOC(=O)C1CCCCC1", "d2": "CC(C)Cc1ccccc1", "d3": "CCN(CC)CCNC(=O)c1ccc(N)cc1"}
PRO = {"p1": "MKVLAGGKSTAAGLLKSV", "p2": "AAGLLKSAAVVMKVLAG", "p3": "KKKGSGKTAAVLMKVAA", "p4": "VVVMAGGLKSTAAKKGS"}


@pytest.fixture
def fake_root(tmp_path):
    (tmp_path / "folds").mkdir()
    json.dump(LIG, open(tmp_path / "ligands_can.txt", "w"))
    json.dump(PRO, open(tmp_path / "proteins.txt", "w"))
    Y = np.random.default_rng(0).uniform(10, 5000, (3, 4))
    Y[1, 2] = np.nan
    pickle.dump(Y, open(tmp_path / "Y", "wb"))
    json.dump([[2, 3], [4, 5], [6, 7], [8, 9], [10]], open(tmp_path / "folds" / "train_fold_setting1.txt", "w"))
    json.dump([0, 1], open(tmp_path / "folds" / "test_fold_setting1.txt", "w"))
    return tmp_path


def small_cfg(root, **kw):
    base = dict(data_root=str(root), max_len={"ps": 12, "ls": 10, "pdm": 8, "lmcs": 6}, ls_k=4, kernel=3,
                batch_size=4, epochs=2, deepsmiles=False)
    base.update(kw)
    return WideConfig(**base)


def test_arrays_have_one_row_per_protein_or_drug(fake_root):
    d = load_widedta(small_cfg(fake_root))
    assert d.arrays["ps"].shape == (4, 12) and d.arrays["ls"].shape == (3, 10)
    assert d.arrays["ps"].dtype.kind == "i" and d.arrays["ps"].min() >= 0


def test_dataset_item_uses_protein_index_for_ps_and_drug_index_for_ls(fake_root):
    d = load_widedta(small_cfg(fake_root))
    ps, ls, y = WideDataset(d, d.base.train_idx)[0]
    k = d.base.train_idx[0]
    assert torch.equal(ps, torch.from_numpy(d.arrays["ps"][d.base.cols[k]]).long())
    assert torch.equal(ls, torch.from_numpy(d.arrays["ls"][d.base.rows[k]]).long())
    assert y.item() == pytest.approx(d.base.labels[k])


def test_unknown_module_and_missing_prosite_path(fake_root):
    with pytest.raises(ValueError):
        load_widedta(small_cfg(fake_root, modules=("ps", "nope")))
    with pytest.raises(ValueError):
        load_widedta(small_cfg(fake_root, modules=("ps", "pdm")))


def test_pdm_module_with_prosite_file(fake_root, tmp_path):
    p = tmp_path / "prosite.dat"
    p.write_text("ID   T; PATTERN.\nAC   PS1;\nPA   G-x(2)-K.\n//\n")
    d = load_widedta(small_cfg(fake_root, modules=("pdm", "ls"), prosite_path=str(p)))
    assert d.arrays["pdm"].shape == (4, 8)
    assert (d.arrays["pdm"][0] > 0).any()          # p1 contains G-x-x-K


def test_lmcs_module(fake_root):
    pytest.importorskip("rdkit")
    d = load_widedta(small_cfg(fake_root, modules=("ps", "lmcs"), mcs_cache=str(fake_root / "mcs.json")))
    assert d.arrays["lmcs"].shape == (3, 6) and (d.arrays["lmcs"] > 0).any()
    assert (fake_root / "mcs.json").exists()


@pytest.mark.parametrize("mods", [("ps", "ls"), ("ps", "pdm", "ls"), ("ps", "pdm", "ls", "lmcs")])
def test_model_forward_for_any_module_combo(mods):
    cfg = WideConfig(kernel=3)
    sizes = {m: 50 for m in mods}
    model = WideDTA(sizes, cfg)
    xs = [torch.randint(1, 51, (5, 20)) for _ in mods]
    assert model(*xs).shape == (5,)


def test_padding_embedding_zero_and_all_params_get_gradients():
    cfg = WideConfig(kernel=3)
    model = WideDTA({"ps": 30, "ls": 30}, cfg)
    assert torch.all(model.blocks["ps"].embed.weight[0] == 0)
    xs = [torch.randint(0, 31, (4, 20)) for _ in range(2)]
    nn.MSELoss()(model(*xs), torch.ones(4)).backward()
    assert not [n for n, p in model.named_parameters() if p.grad is None]
    assert torch.all(model.blocks["ps"].embed.weight.grad[0] == 0)


def test_wrong_number_of_inputs_is_rejected():
    model = WideDTA({"ps": 30, "ls": 30}, WideConfig(kernel=3))
    with pytest.raises(AssertionError):
        model(torch.randint(1, 31, (2, 20)))


def test_can_overfit_a_tiny_batch():
    torch.manual_seed(1)
    model = WideDTA({"ps": 30, "ls": 30}, WideConfig(kernel=3))
    xs = [torch.randint(1, 31, (8, 20)) for _ in range(2)]
    y = torch.linspace(5, 9, 8)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = None
    for _ in range(150):
        opt.zero_grad()
        loss = nn.MSELoss()(model(*xs), y)
        loss.backward(); opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.1 * first


def test_generic_engine_trains_wideDTA_and_still_handles_two_inputs(fake_root):
    d = load_widedta(small_cfg(fake_root))
    model = WideDTA({m: len(v) for m, v in d.vocabs.items()}, small_cfg(fake_root))
    loader = DataLoader(WideDataset(d, d.base.train_idx), batch_size=4)
    opt = torch.optim.Adam(model.parameters())
    assert np.isfinite(train_one_epoch(model, loader, opt, nn.MSELoss(), torch.device("cpu")))
    m, preds, trues = evaluate(model, loader, torch.device("cpu"))
    assert preds.shape == trues.shape and np.isfinite(m["mse"])

    class Toy(nn.Module):                         # a 2-input model, like DeepDTA's (drug, protein)
        def __init__(self):
            super().__init__(); self.l = nn.Linear(2, 1)
        def forward(self, a, b):
            return self.l(torch.stack([a.float().mean(1), b.float().mean(1)], 1)).squeeze(1)
    toy_loader = [(torch.randint(0, 5, (4, 6)), torch.randint(0, 5, (4, 6)), torch.ones(4))]
    assert np.isfinite(train_one_epoch(Toy(), toy_loader, torch.optim.SGD(Toy().parameters(), 0.01), nn.MSELoss(), torch.device("cpu")))
