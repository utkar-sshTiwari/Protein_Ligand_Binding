import json
import pickle

import numpy as np
import pytest
import torch

pytest.importorskip("rdkit")
from benchmark import summarize, to_markdown
from deepdta.registry import MODELS, build_experiment
from deepdta.trainer import fit_model

LIG = {"d1": "CCOC(=O)C1CCCCC1", "d2": "CC(C)Cc1ccccc1", "d3": "CCN(CC)CCNC(=O)c1ccc(N)cc1"}
PRO = {"p1": "MKVLAGGKSTAAGLLKSV", "p2": "AAGLLKSAAVVMKVLAG", "p3": "KKKGSGKTAAVLMKVAA", "p4": "VVVMAGGLKSTAAKKGS"}


@pytest.fixture
def fake_root(tmp_path):
    (tmp_path / "folds").mkdir()
    json.dump(LIG, open(tmp_path / "ligands_can.txt", "w")); json.dump(PRO, open(tmp_path / "proteins.txt", "w"))
    Y = np.random.default_rng(0).uniform(10, 5000, (3, 4)); Y[1, 2] = np.nan
    pickle.dump(Y, open(tmp_path / "Y", "wb"))
    json.dump([[2, 3], [4, 5], [6, 7], [8, 9], [10]], open(tmp_path / "folds" / "train_fold_setting1.txt", "w"))
    json.dump([0, 1], open(tmp_path / "folds" / "test_fold_setting1.txt", "w"))
    return tmp_path


def test_summary_and_markdown_table():
    rows = [{"model": "a", "seed": s, "test_ci": 0.8 + 0.01 * s, "test_mse": 0.5, "test_rmse": 0.7, "test_pearson": 0.6, "params": 10} for s in range(2)]
    s = summarize(rows)
    assert s["a"]["n"] == 2 and s["a"]["test_ci"][0] == pytest.approx(0.805)
    assert "| a |" in to_markdown(s) and "±" in to_markdown(s)


@pytest.mark.parametrize("name", ["deepdta", "widedta", "graphdta_gcn"])
def test_registry_builds_and_trains_each_family(name, fake_root):
    kw = {"protein_max_len": 20} if name.startswith("graphdta") else {}
    exp = build_experiment(name, str(fake_root), batch_size=4, **kw)
    train, val, test = exp["loaders"]
    batch = next(iter(train))
    assert len(batch) >= 3 and batch[-1].shape[0] <= 4            # inputs..., label
    if name == "deepdta":                                           # tiny strings would be shorter than the conv kernels
        pytest.skip("DeepDTA needs the default sequence lengths (covered in the real-data smoke run)")
    res = fit_model(exp["model"], train, val, test, epochs=1, lr=1e-3, device=torch.device("cpu"), log=None)
    assert np.isfinite(res["test"]["mse"]) and res["best_epoch"] == 1


def test_unknown_model_rejected(fake_root):
    with pytest.raises(ValueError):
        build_experiment("nope", str(fake_root))
